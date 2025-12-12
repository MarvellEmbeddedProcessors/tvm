# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
# pylint: disable=unused-argument, not-context-manager
"""Mrvl quantization toolkit."""

import logging
import numpy as np
from tvm.contrib import graph_executor
import tvm
from tvm.ir import IRModule
from tvm.relay.transform import _ffi_api


from .. import _quantize
from ...quantize.quantize import (
    _bind_params,
    current_qconfig,
    annotate,
)
from ...quantize._annotate import (
    _get_expr_kind,
    _forward_op,
    attach_simulated_quantize,
    QAnnotateExpr,
    quantize_context,
    QAnnotateKind,
)
from ... import expr as _expr
from ... import transform as _transform
from ... import build_module as _build_module
from ... import op as _op
from ... import analysis as _analysis
from ..kl_divergence import _find_scale_by_kl


class MrvlAnnotate:
    """Marvell annotation to add min/max information for
    tensors to enable quantization workflows"""

    def __init__(self):
        self.older_attr = {}

    def no_annotate(self, ref_call, new_args, ctx):
        return None

    def mrvl_single_args_rewrite(self, ref_call, new_args, ctx):
        """Rewrite function for ops with single arg"""
        if quantize_context().check_to_skip(ref_call):
            return None
        expr_kind = _get_expr_kind(new_args[0])
        expr = attach_simulated_quantize(expr_kind[0], QAnnotateKind.INPUT)
        expr = _forward_op(ref_call, [expr])
        expr = attach_simulated_quantize(expr, QAnnotateKind.INPUT)
        return QAnnotateExpr(expr, QAnnotateKind.ACTIVATION)

    def mrvl_two_args_rewrite(self, ref_call, new_args, ctx):
        """Rewrite function for ops with 2 args (in, weight)"""
        if quantize_context().check_to_skip(ref_call):
            return None

        lhs_expr_kind = _get_expr_kind(new_args[0])
        rhs_expr_kind = _get_expr_kind(new_args[1])

        lhs_expr = attach_simulated_quantize(lhs_expr_kind[0], QAnnotateKind.INPUT)

        assert rhs_expr_kind[1] is None
        rhs_expr = attach_simulated_quantize(rhs_expr_kind[0], QAnnotateKind.WEIGHT)

        expr = _forward_op(ref_call, [lhs_expr, rhs_expr])
        expr = attach_simulated_quantize(expr, QAnnotateKind.INPUT)

        return QAnnotateExpr(expr, QAnnotateKind.ACTIVATION)

    def mrvl_add_mul_rewrite(self, ref_call, new_args, ctx):
        """Rewrite function for add"""
        if quantize_context().check_to_skip(ref_call):
            return None

        lhs_expr, lhs_kind = _get_expr_kind(new_args[0])
        rhs_expr, rhs_kind = _get_expr_kind(new_args[1])
        if lhs_kind is None and rhs_kind is None:
            lhs_expr = attach_simulated_quantize(lhs_expr, QAnnotateKind.INPUT)
            rhs_expr = attach_simulated_quantize(rhs_expr, QAnnotateKind.INPUT)
            expr = _forward_op(ref_call, [lhs_expr, rhs_expr])
            expr = attach_simulated_quantize(expr, QAnnotateKind.INPUT)
            return QAnnotateExpr(expr, QAnnotateKind.ACTIVATION)

        if lhs_kind is None and rhs_kind is not None:
            # quantize lhs to INPUT field if it is normal expression
            assert rhs_kind in [QAnnotateKind.INPUT, QAnnotateKind.ACTIVATION]
            lhs_expr = attach_simulated_quantize(lhs_expr, QAnnotateKind.INPUT)
            expr = _forward_op(ref_call, [lhs_expr, rhs_expr])
            expr = attach_simulated_quantize(expr, QAnnotateKind.INPUT)
            return QAnnotateExpr(expr, QAnnotateKind.INPUT)

        if lhs_kind is not None and rhs_kind is None:
            lhs_expr = attach_simulated_quantize(lhs_expr, QAnnotateKind.INPUT)
            if _analysis.check_constant(rhs_expr):
                # - introduced by batch_norm: add(out, const)
                rhs_expr = attach_simulated_quantize(rhs_expr, QAnnotateKind.WEIGHT)
            else:
                rhs_expr = attach_simulated_quantize(rhs_expr, QAnnotateKind.INPUT)
            expr = _forward_op(ref_call, [lhs_expr, rhs_expr])
            expr = attach_simulated_quantize(expr, QAnnotateKind.INPUT)
            return QAnnotateExpr(expr, QAnnotateKind.INPUT)

        if lhs_kind is not None and rhs_kind is not None:
            if lhs_kind == QAnnotateKind.INPUT and rhs_kind == QAnnotateKind.INPUT:
                expr = _forward_op(ref_call, [lhs_expr, rhs_expr])
                expr = attach_simulated_quantize(expr, QAnnotateKind.INPUT)
                return QAnnotateExpr(expr, QAnnotateKind.INPUT)
            if lhs_kind == QAnnotateKind.ACTIVATION and rhs_kind == QAnnotateKind.ACTIVATION:
                rhs_expr = attach_simulated_quantize(rhs_expr, QAnnotateKind.INPUT)
                expr = _forward_op(ref_call, [lhs_expr, rhs_expr])
                expr = attach_simulated_quantize(expr, QAnnotateKind.INPUT)
                return QAnnotateExpr(expr, QAnnotateKind.ACTIVATION)
            if (lhs_kind == QAnnotateKind.ACTIVATION and rhs_kind == QAnnotateKind.INPUT) or (
                lhs_kind == QAnnotateKind.INPUT and rhs_kind == QAnnotateKind.ACTIVATION
            ):
                expr = _forward_op(ref_call, [lhs_expr, rhs_expr])
                expr = attach_simulated_quantize(expr, QAnnotateKind.INPUT)
                return QAnnotateExpr(expr, QAnnotateKind.ACTIVATION)
        return None

    def register_op_annotate(self, op_name, function):
        """Register custom annotate rewrite function"""
        op = tvm.relay.op.get(op_name)
        self.older_attr[op_name] = op.get_attr("FQAnnotateRewrite")
        op.reset_attr("FQAnnotateRewrite")
        op.set_attr("FQAnnotateRewrite", function)

    def mrvl_quantization_init(self):
        """Function to register custom Mrvl annotate functions with
        level=11 to use instead of original annoatate functions in
        TVM quantization flow.
        """
        self.register_op_annotate("nn.relu", self.mrvl_single_args_rewrite)
        self.register_op_annotate("sigmoid", self.mrvl_single_args_rewrite)
        self.register_op_annotate("tanh", self.mrvl_single_args_rewrite)
        self.register_op_annotate("nn.bias_add", self.mrvl_two_args_rewrite)
        self.register_op_annotate("nn.conv2d", self.mrvl_two_args_rewrite)
        self.register_op_annotate("nn.conv2d_transpose", self.mrvl_two_args_rewrite)
        self.register_op_annotate("nn.max_pool2d", self.mrvl_single_args_rewrite)
        self.register_op_annotate("nn.dense", self.mrvl_two_args_rewrite)
        self.register_op_annotate("add", self.mrvl_add_mul_rewrite)
        self.register_op_annotate("strided_slice", self.mrvl_single_args_rewrite)
        self.register_op_annotate("nn.global_avg_pool2d", self.no_annotate)
        self.register_op_annotate("multiply", self.mrvl_add_mul_rewrite)


class MrvlQuantize:
    """Collect min/max values by performing simulation with calibration data
    and populate values in the simulated_quantize annotations.
    """

    def __init__(self):
        """Initialize class"""
        self.input_min = []
        self.input_max = []
        self.weight_idx = 0

    def mrvl_get_profile_runtime(self, mod, debug=False):
        """Create runtime to perform measurement"""
        func = mod["main"]
        func = _quantize.CreateStatsCollector(func)

        if tvm.target.Target.current():
            target = tvm.target.Target.current()
            dev = tvm.device(target.kind.name)
        else:
            target = "llvm"
            dev = tvm.device(target)
        with tvm.transform.PassContext(opt_level=3):
            lib = _build_module.build(func, target=target)
        runtime = graph_executor.GraphModule(lib["default"](dev))
        return runtime

    def mrvl_collect_stats(self, mod, dataset, chunk_by=-1, debug=False):
        """Given an annotated graph, create a profile graph to collect profile data from the
        calibration dataset. This pass collects simulated_quantize op input into a tuple.
        Simulated_quantize ops are rewritten to identity mode. The tuple is the output of
        the profile graph.

        Parameters
        ----------
        mod: Module
            The simulation graph after annotation.

        dataset: Iterable[NDArray]
            The calibration dataset.

        chunk_by: optional, int
            The size of chunk to be returned in one iteration. It is meant to be
            used for reducing memory usage. If not specified, return samples for
            all layers in one chunk.

        Returns
        -------
        ret: Iterable[list of ndarray]
            List of output data of each layer, chunked by the chunk_by parameter
        """
        logging.info("collecting statistics for calibration...")
        runtime = self.mrvl_get_profile_runtime(mod, debug=debug)
        num_outputs = runtime.get_num_outputs()
        chunk_by = num_outputs if chunk_by == -1 else chunk_by

        for i in range(0, num_outputs, chunk_by):
            outputs = [[] for i in range(min(chunk_by, num_outputs - i))]
            for batch in dataset:
                runtime.set_input(**batch)
                runtime.run()
                for j in range(i, min(i + chunk_by, num_outputs)):
                    outputs[j - i].append(runtime.get_output(j).numpy())
            yield [np.concatenate(output).reshape(-1) for output in outputs]

    def mrvl_scale(self, mod, dataset, use_kl_scale, debug=False):
        """Mrvl Quantization flow  populates index, min_val, & max_val in the
        simulated_quantize arg fields."""
        cfg = current_qconfig()
        chunk_by = cfg.calibrate_chunk_by
        samples = None
        counter = 0
        for samples in self.mrvl_collect_stats(mod, dataset, chunk_by, debug=debug):
            counter += 1
            if debug:
                print("Collecting info from sample number {num}".format(num=counter))
            if use_kl_scale:
                for sample in samples:
                    kl_scale = _find_scale_by_kl(sample)
                    self.input_min.append(kl_scale)
                    self.input_max.append(kl_scale)
            else:
                numbered = enumerate(samples)
                for _, word in numbered:
                    self.input_min.append(np.min(word))
                    self.input_max.append(np.max(word))

        def func(_):
            index = func.idx
            if debug:
                print("Tensor Index is", index, "\n")
                print("Tensor min is", self.input_min[index], "\n")
                print("Tensor max is", self.input_max[index], "\n")
            func.idx += 1
            return (
                index,
                self.input_min[index],
                self.input_max[index],
            )

        func.idx = 0
        return func

    def mrvl_set_params(self, mod, input_scale_func, weight_scale_func):
        """Set min/max values for the simulated_quantize annotation op"""
        quantize_op = _op.get("relay.op.annotation.simulated_quantize")
        const_params = {}

        def mrvl_visit_func(expr):
            """visitor function for traverse"""
            if isinstance(expr, _expr.Call) and expr.op == quantize_op:
                _, idx, min_val, max_val = expr.args
                attrs = expr.attrs
                kind = attrs.kind

                if kind == QAnnotateKind.WEIGHT:
                    assert isinstance(expr.args[0], _expr.Constant)
                    index, min_v, max_v = weight_scale_func(expr)
                else:
                    index, min_v, max_v = input_scale_func(expr)

                def _make_const(val):
                    return _expr.const(val, "float32")

                const_params[idx] = _make_const(index)
                const_params[min_val] = _make_const(min_v)
                const_params[max_val] = _make_const(max_v)

        main_func = mod["main"]
        _analysis.post_order_visit(main_func, mrvl_visit_func)
        main_func = _expr.bind(main_func, const_params)
        func_dict = {}
        for global_var, func in mod.functions.items():
            if global_var.name_hint != "main":
                func_dict[global_var] = func
        return IRModule.from_expr(main_func, func_dict)

    # weight scale function
    def mrvl_weight_scale(self, sq_call):
        """calculate min and max values for weights"""
        var = sq_call.args[0]
        assert isinstance(var, _expr.Constant)
        min_val = np.min(var.data.numpy())
        max_val = np.max(var.data.numpy())
        idx = self.weight_idx
        self.weight_idx += 1
        return (
            idx,
            min_val,
            max_val,
        )

    def mrvl_calibrate(self, dataset=None, debug=False):
        """The calibrate procedure will try to calculate the minimum and
        maximum values for each tensor in the graph.

        Parameters
        ---------
        dataset: Optional[Iterable[NDArray]]
            The calibration dataset.

        Returns
        -------
        ret: Function
            The module pass function.
        """

        def mrvl_wrapped_func(mod, _):
            """make transform.module pass happy"""
            cfg = current_qconfig()

            if cfg.calibrate_mode == "mrvl_max_scale":
                input_scale_func = self.mrvl_scale(mod, dataset, use_kl_scale=False, debug=debug)
            elif cfg.calibrate_mode == "mrvl_kl_scale":
                input_scale_func = self.mrvl_scale(mod, dataset, use_kl_scale=True, debug=debug)
            else:
                raise ValueError("Unsupported calibrate mode {}".format(cfg.calibrate_mode))

            if cfg.weight_scale == "mrvl_weight":
                weight_scale_func = self.mrvl_weight_scale
            else:
                raise ValueError("Unknown weight scale mode {}".format(cfg.weight_scale))

            return self.mrvl_set_params(mod, input_scale_func, weight_scale_func)

        return mrvl_wrapped_func

    def mrvl_prerequisite_optimize(self, mod, params=None):
        """Prerequisite optimization passes for quantization."""
        optimize = tvm.transform.Sequential(
            [
                _transform.FoldConstant(),
                _transform.SimplifyExpr(),
                _transform.FoldConstant(),
            ]
        )

        if params:
            mod["main"] = _bind_params(mod["main"], params)

        mod = optimize(mod)
        return mod

    def mrvl_quantize(self, mod, params=None, dataset=None, debug=False):
        """The quantization procedure. Before running the three main
        procedure of quantization, "annotate", "calibrate" and "SimQIdentity"
        , we need to do "FoldConstant" first for optimizing.

        Parameters
        ---------
        mod: Module
            The original module.

        params : dict of str to NDArray
            Input parameters to the graph that do not change
            during inference time. Used for constant folding.

        dataset: list of dict of Var -> NDArray
            The calibration dataset.

        Returns
        -------
        ret: Function
            The graph after annotation with min max values for each
            intermediate tensor.
            The annotate ops will look like the example below:
            %1 = relay.op.annotation.simulated_quantize(%0, index, min_val, max_val, kind=0)
        """
        mod = self.mrvl_prerequisite_optimize(mod, params)
        # Register Marvell Annotator
        mrvl_annotate = MrvlAnnotate()
        mrvl_annotate.mrvl_quantization_init()

        calibrate_pass = tvm.transform.module_pass(
            self.mrvl_calibrate(dataset, debug=debug), opt_level=1, name="QuantizeCalibrate"
        )
        # After calibration, convert all simulated_quantize ops to identity (kind=0, no computation)
        quant_passes = [annotate(), calibrate_pass, _ffi_api.SimQuantizeIdentity()]
        quantize_seq = tvm.transform.Sequential(quant_passes)
        with tvm.transform.PassContext(
            opt_level=3, required_pass=["QuantizeAnnotate", "QuantizeCalibrate"]
        ):
            with quantize_context():
                mod = quantize_seq(mod)

        return mod
