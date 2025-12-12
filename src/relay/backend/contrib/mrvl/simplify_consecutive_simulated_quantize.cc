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
 * \file src/relay/backend/contrib/mrvl/simplify_consecutive_simulated_quantize.cc
 * \brief Removes redundant consecutive simulated quantize instrumentation in the IR
 */

#include <tvm/relay/dataflow_matcher.h>
#include <tvm/relay/expr.h>
#include <tvm/relay/expr_functor.h>
#include <tvm/relay/transform.h>
#include <tvm/runtime/logging.h>

#include "../../../op/tensor/transform.h"
#include "../../../quantize/quantize.h"
#include "../../../transforms/pattern_utils.h"
#include "../../../transforms/simplify_expr.h"

namespace tvm {
namespace relay {
namespace contrib {
namespace mrvl {
/*!
 * \brief b = simulated_quantize(a)     =====>    c = simulated_quantize(a)
          c = simulated_quantize(b)
 */
class SimplifyConsecutiveSimulatedQuantize : public DFPatternRewrite {
 public:
  SimplifyConsecutiveSimulatedQuantize() {
    x_ = IsWildcard();
    value1_ = IsConstant();
    value2_ = IsConstant();
    value3_ = IsConstant();
    value4_ = IsConstant();
    value5_ = IsConstant();
    value6_ = IsConstant();
    simq_ = IsOp("relay.op.annotation.simulated_quantize")({x_, value1_, value2_, value3_});
    pattern_ = IsOp("relay.op.annotation.simulated_quantize")({simq_, value4_, value5_, value6_});
  }

  Expr Callback(const Expr& pre, const Expr& post,
                const Map<DFPattern, Array<Expr>>& node_map) const override {
    auto x = node_map[simq_][0];
    return x;
  }

 private:
  /*! \brief Pattern input */
  DFPattern x_;
  DFPattern simq_;
  DFPattern value1_;
  DFPattern value2_;
  DFPattern value3_;
  DFPattern value4_;
  DFPattern value5_;
  DFPattern value6_;
};

Expr SimplifyConsecutive_SimulatedQuantize(const Expr& expr, const IRModule& mod) {
  // the rewrites will be applied in the given order, and repeated until fixed point
  DFPatternRewriteComposer composer;
  composer.AddRewrite<SimplifyConsecutiveSimulatedQuantize>();
  return RewritePatterns(composer.MakeCallbacks(), expr, mod);
}
}  // namespace mrvl
}  // namespace contrib

namespace transform {
Pass SimplifyConsecutiveSimulatedQuantize() {
  runtime::TypedPackedFunc<Function(Function, IRModule, PassContext)> pass_func =
      [=](Function f, IRModule m, PassContext pc) {
        return Downcast<Function>(
            tvm::relay::contrib::mrvl::SimplifyConsecutive_SimulatedQuantize(f, m));
      };
  return CreateFunctionPass(pass_func, 0, "SimplifyConsecutiveSimulatedQuantize", {"InferType"});
}

TVM_REGISTER_GLOBAL("relay._transform.SimplifyConsecutiveSimulatedQuantize")
    .set_body_typed(SimplifyConsecutiveSimulatedQuantize);
}  // namespace transform
}  // namespace relay
}  // namespace tvm
