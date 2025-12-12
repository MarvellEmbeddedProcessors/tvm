/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

/*!
 * \file simplify_batchnorm.cc
 */
// Simplifies batchnorm if it is preceded by a convolution

#include <tvm/relay/analysis.h>
#include <tvm/relay/attrs/nn.h>
#include <tvm/relay/expr_functor.h>
#include <tvm/relay/op.h>
#include <tvm/relay/transform.h>
#include <tvm/runtime/registry.h>

#include "../../../transforms/pattern_utils.h"

namespace tvm {
namespace relay {

bool Mrvl_enable_fold_scale_axis = false;

Expr CustomBatchNormToInferUnpack(const Attrs attrs, Expr data, Expr gamma, Expr beta,
                                  Expr moving_mean, Expr moving_var, Type tdata) {
  auto ttype = tdata.as<TensorTypeNode>();
  ICHECK(ttype);
  const auto param = attrs.as<BatchNormAttrs>();
  Expr epsilon = MakeConstantScalar(ttype->dtype, static_cast<float>(param->epsilon));
  Expr var_add_eps = Add(moving_var, epsilon);
  Expr sqrt_var = Sqrt(var_add_eps);
  Expr scale = Divide(MakeConstantScalar(ttype->dtype, 1.0f), sqrt_var);

  if (param->scale) {
    scale = Multiply(scale, gamma);
  }
  Expr neg_mean = Negative(moving_mean);
  Expr shift = Multiply(neg_mean, scale);
  if (param->center) {
    shift = Add(shift, beta);
  }

  auto ndim = ttype->shape.size();
  int axis = (param->axis < 0) ? param->axis + ndim : param->axis;
  scale = ExpandBiasToMatchAxis(scale, ndim, {axis});
  shift = ExpandBiasToMatchAxis(shift, ndim, {axis});

  Expr out = Multiply(data, scale);
  out = Add(out, shift);
  return out;
}

// Helper function to check if the previous operation is a convolution
bool IsPrecededByConvOrFc(const Expr& expr) {
  if (const auto* call = expr.as<CallNode>()) {
    if (call->op == Op::Get("nn.conv2d") || call->op == Op::Get("nn.dense")) {
      return true;
    } else if (call->op == Op::Get("add")) {
      // checking if the previous operation is a convolution or Fc
      if (const auto* call1 = call->args[0].as<CallNode>()) {
        if (call1->op == Op::Get("nn.conv2d") || call1->op == Op::Get("nn.dense")) {
          return true;
        }
      }
    }
  }
  return false;
}

class BatchNormSimplifier : public MixedModeMutator {
 public:
  BatchNormSimplifier() : batch_norm_op_(Op::Get("nn.batch_norm")) {}

  Expr Rewrite_(const TupleGetItemNode* n, const Expr& new_e) final {
    const auto* new_n = new_e.as<TupleGetItemNode>();
    if (new_n->index != 0) {
      return new_e;
    }
    if (const auto* call = new_n->tuple.as<CallNode>()) {
      if (call->op == batch_norm_op_) {
        // Only simplify batch norm if it is preceded by a convolution or Fc
        if (IsPrecededByConvOrFc(call->args[0])) {
          Mrvl_enable_fold_scale_axis = true;
          return CustomBatchNormToInferUnpack(call->attrs, call->args[0], call->args[1],
                                              call->args[2], call->args[3], call->args[4],
                                              ty_map_.at(call->args[0]));
        }
      }
    }
    return new_e;
  }

  Expr Rewrite_(const CallNode* n, const Expr& new_n) {
    if (n->op == batch_norm_op_) {
      ty_map_[new_n.as<CallNode>()->args[0]] = n->args[0]->checked_type();
    }
    return new_n;
  }

 private:
  const Op& batch_norm_op_;
  std::unordered_map<Expr, Type, ObjectPtrHash, ObjectPtrEqual> ty_map_;
};

Expr SimplifyCustomInference(const Expr& e) { return BatchNormSimplifier().Mutate(e); }

namespace transform {

Pass MarvellSimplifyBatchNorm() {
  runtime::TypedPackedFunc<Function(Function, IRModule, PassContext)> pass_func =
      [=](Function f, IRModule m, PassContext pc) {
        return Downcast<Function>(SimplifyCustomInference(f));
      };
  return CreateFunctionPass(pass_func, 0, "MarvellSimplifyBatchNorm", {"InferType"});
}

TVM_REGISTER_GLOBAL("relay._transform.MarvellSimplifyBatchNorm")
    .set_body_typed(MarvellSimplifyBatchNorm);

}  // namespace transform
// this is a new pass to get the flag Mrvl_enable_fold_scale_axis
TVM_REGISTER_GLOBAL("relay._transform.GetFlag").set_body_typed([]() {
  return Mrvl_enable_fold_scale_axis;
});
// namespace transform

}  // namespace relay
}  // namespace tvm
