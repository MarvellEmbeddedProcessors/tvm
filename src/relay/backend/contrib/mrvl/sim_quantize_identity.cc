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
 * \file src/relay/backend/contrib/mrvl/sim_quantize_identity.cc
 * \brief Marvell MLIP specific API
 */

#include <tvm/relay/dataflow_matcher.h>
#include <tvm/relay/expr.h>
#include <tvm/relay/expr_functor.h>
#include <tvm/relay/transform.h>
#include <tvm/runtime/logging.h>

#include <limits>
#include <utility>

#include "../../../op/tensor/transform.h"
#include "../../../quantize/quantize.h"
#include "../../../transforms/pattern_utils.h"
#include "../../../transforms/simplify_expr.h"

namespace tvm {
namespace relay {
namespace contrib {
namespace mrvl {

/*!
 * \brief SimQuantizeIdentity Pass changes all simulated_quantize
 * ops to identity
 */
class SimQIdentity : public DFPatternRewrite {
 public:
  SimQIdentity() {
    x_ = IsWildcard();
    scale_ = IsWildcard();
    min_ = IsWildcard();
    max_ = IsWildcard();
    auto trans = IsOp("relay.op.annotation.simulated_quantize");
    pattern_ = trans({x_, scale_, min_, max_});
  }

  Expr Callback(const Expr& pre, const Expr& post,
                const Map<DFPattern, Array<Expr>>& node_map) const override {
    Call simq_call = Downcast<Call>(post);
    auto attrs = simq_call->attrs.as<tvm::relay::quantize::SimulatedQuantizeAttrs>();
    // update the attributes to make kind as identity
    auto new_attrs = make_object<tvm::relay::quantize::SimulatedQuantizeAttrs>();
    new_attrs->kind = tvm::relay::quantize::QAnnotateKind::kQIdentity;
    new_attrs->sign = attrs->sign;
    new_attrs->rounding = attrs->rounding;
    Expr identity_quantize = Call(simq_call->op, simq_call->args, Attrs{new_attrs}, {});
    return identity_quantize;
  }

 private:
  /*! \brief Pattern input */
  DFPattern x_;
  DFPattern scale_;
  DFPattern min_;
  DFPattern max_;
};

Expr SimQuantizeIdentity(const Expr& expr, const IRModule& mod) {
  // the rewrites will be applied in the given order, and repeated until fixed point
  DFPatternRewriteComposer composer;
  composer.AddRewrite<SimQIdentity>();
  return RewritePatterns(composer.MakeCallbacks(), expr, mod);
}

}  // namespace mrvl
}  // namespace contrib

namespace transform {

Pass SimQuantizeIdentity() {
  runtime::TypedPackedFunc<Function(Function, IRModule, PassContext)> pass_func =
      [=](Function f, IRModule m, PassContext pc) {
        return Downcast<Function>(tvm::relay::contrib::mrvl::SimQuantizeIdentity(f, m));
      };
  return CreateFunctionPass(pass_func, 0, "SimQuantizeIdentity", {"InferType"});
}

TVM_REGISTER_GLOBAL("relay._transform.SimQuantizeIdentity").set_body_typed(SimQuantizeIdentity);

}  // namespace transform

}  // namespace relay
}  // namespace tvm
