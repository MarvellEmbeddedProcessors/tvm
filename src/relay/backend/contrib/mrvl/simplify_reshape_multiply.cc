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
 * \file src/relay/backend/contrib/mrvl/simplify_reshape_multiply.cc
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
#include "../../../transforms/pattern_utils.h"
#include "../../../transforms/simplify_expr.h"
namespace tvm {
namespace relay {
namespace contrib {
namespace mrvl {
/*!
 * \brief SimplifyReshapeMultiply, which does not change any axes.
 */
class SimplifyReshapeMultiply : public DFPatternRewrite {
 public:
  SimplifyReshapeMultiply() {
    x_ = IsWildcard();
    y_ = IsWildcard();
    transform1_ = IsOp("layout_transform")({x_});
    reshape1_ = IsOp("reshape")({transform1_});
    transform2_ = IsOp("layout_transform")({y_});
    reshape2_ = IsOp("reshape")({transform2_});
    mul_ = IsOp("multiply")({reshape1_, reshape2_});
    reshape3_ = IsOp("reshape")({mul_});
    pattern_ = IsOp("layout_transform")({reshape3_});
  }
  Expr Callback(const Expr& pre, const Expr& post,
                const Map<DFPattern, Array<Expr>>& node_map) const override {
    auto x = Downcast<Call>(node_map[x_][0]);
    auto y = Downcast<Call>(node_map[y_][0]);
    const auto input_shape1 = Downcast<TensorType>(x->checked_type())->shape;
    const auto input_shape2 = Downcast<TensorType>(y->checked_type())->shape;
    const auto post_shape = Downcast<TensorType>(post->checked_type())->shape;
    bool drop = input_shape1 == input_shape2 && input_shape1 == post_shape;
    if (drop) return Call(Op::Get("multiply"), {x, y});
    return post;
  }

 private:
  /*! \brief Pattern input */
  DFPattern x_;
  DFPattern y_;
  DFPattern transform1_;
  DFPattern transform2_;
  DFPattern reshape1_;
  DFPattern reshape2_;
  DFPattern reshape3_;
  DFPattern mul_;
};

Expr SimplifyReshape_Multiply(const Expr& expr, const IRModule& mod) {
  // the rewrites will be applied in the given order, and repeated until fixed point
  DFPatternRewriteComposer composer;
  composer.AddRewrite<SimplifyReshapeMultiply>();
  return RewritePatterns(composer.MakeCallbacks(), expr, mod);
}
}  // namespace mrvl
}  // namespace contrib
namespace transform {
Pass SimplifyReshapeMultiply() {
  runtime::TypedPackedFunc<Function(Function, IRModule, PassContext)> pass_func =
      [=](Function f, IRModule m, PassContext pc) {
        return Downcast<Function>(tvm::relay::contrib::mrvl::SimplifyReshape_Multiply(f, m));
      };
  return CreateFunctionPass(pass_func, 0, "SimplifyReshapeMultiply", {"InferType"});
}
TVM_REGISTER_GLOBAL("relay._transform.SimplifyReshapeMultiply")
    .set_body_typed(SimplifyReshapeMultiply);
}  // namespace transform
}  // namespace relay
}  // namespace tvm
