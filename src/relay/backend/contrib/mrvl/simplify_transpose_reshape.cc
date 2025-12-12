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
class SimplifyTransposeReshape : public DFPatternRewrite {
 public:
  SimplifyTransposeReshape() {
    x_ = IsWildcard();
    transform_ = IsOp("layout_transform")({x_});
    pattern_ = IsOp("reshape")({transform_});
  }
  Expr Callback(const Expr& pre, const Expr& post,
                const Map<DFPattern, Array<Expr>>& node_map) const override {
    auto x = Downcast<Call>(node_map[x_][0]);
    auto trans = Downcast<Call>(node_map[transform_][0]);
    // Transform Attributes
    auto attr_trans = trans->attrs.as<LayoutTransformAttrs>();
    Layout src_layout(attr_trans->src_layout);
    Layout dst_layout(attr_trans->dst_layout);
    const auto input_shape = Downcast<TensorType>(x->checked_type())->shape;
    const auto post_shape = Downcast<TensorType>(post->checked_type())->shape;
    if (src_layout.Equals(Layout("NHWC")) && dst_layout.Equals(Layout("NCHW"))) {
      int inp_dim = input_shape.size();
      int out_dim = post_shape.size();
      bool drop = true;
      if (inp_dim == out_dim) {
        for (int i = 0; i < inp_dim; ++i) {
          int64_t d1 = static_cast<int64_t>(input_shape[i].as<IntImmNode>()->value);
          int64_t d2 = static_cast<int64_t>(post_shape[i].as<IntImmNode>()->value);
          if (d1 != d2) {
            drop = false;
          }
        }
      }
      if (drop) return x;
    }
    return post;
  }

 private:
  /*! \brief Pattern input */
  DFPattern x_;
  DFPattern transform_;
};

Expr SimplifyTranspose_Reshape(const Expr& expr, const IRModule& mod) {
  // the rewrites will be applied in the given order, and repeated until fixed point
  DFPatternRewriteComposer composer;
  composer.AddRewrite<SimplifyTransposeReshape>();
  return RewritePatterns(composer.MakeCallbacks(), expr, mod);
}
}  // namespace mrvl
}  // namespace contrib
namespace transform {
Pass SimplifyTransposeReshape() {
  runtime::TypedPackedFunc<Function(Function, IRModule, PassContext)> pass_func =
      [=](Function f, IRModule m, PassContext pc) {
        return Downcast<Function>(tvm::relay::contrib::mrvl::SimplifyTranspose_Reshape(f, m));
      };
  return CreateFunctionPass(pass_func, 0, "SimplifyTransposeReshape", {"InferType"});
}
TVM_REGISTER_GLOBAL("relay._transform.SimplifyTransposeReshape")
    .set_body_typed(SimplifyTransposeReshape);
}  // namespace transform
}  // namespace relay
}  // namespace tvm
