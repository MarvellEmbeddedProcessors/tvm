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
 * \file src/relay/backend/contrib/mrvl/mrvl_regions.cc
 *
 * \brief After operators have been annotated with the targets that support
 * them, this mrvl_regions pass creates Mrvl regions of the fused operators
 * for Mrvl and LLVM. It is guaranteed that the regions will have a topological
 * ordering so that no data dependency issues exist.
 *
 * This pass only introduces annotations to indicate the regions.
 * mrvl_partition_graph must subsequently be called to lift these regions out
 * as external functions.
 */

#include <assert.h>
#include <dmlc/logging.h>
#include <tvm/ir/module.h>
#include <tvm/relay/analysis.h>
#include <tvm/relay/attrs/annotation.h>
#include <tvm/relay/error.h>
#include <tvm/relay/expr.h>
#include <tvm/relay/expr_functor.h>
#include <tvm/relay/transform.h>

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../../../analysis/annotated_region_set.h"
#include "../../../transforms/pass_utils.h"
#include "../../name_transforms.h"
#include "../../utils.h"

//////////
// dump either Marvell-simplified debug message or TVM LogMessageImpl()
#define MRVLOG(INFO) MrvlLogMessage().stream()

namespace {
bool mrvl_display_log1 = false;
bool mrvl_display_log2 = true;
std::vector<std::string> MrvlSplitString(const std::string& str, char delim) {
  std::vector<std::string> lines;
  auto ss = std::stringstream{str};
  for (std::string line; std::getline(ss, line, delim);) {
    lines.push_back(line);
  }
  return lines;
}
}  // namespace

class MrvlLogMessage {
 public:
  MrvlLogMessage(const std::string& file, int lineno) : file_(file), lineno_(lineno) {}
  MrvlLogMessage() : file_(""), lineno_(0) {}
  ~MrvlLogMessage() { MrvlLogMessageImpl(file_, lineno_, stream_.str()); }
  std::ostringstream& stream() { return stream_; }

  void MrvlLogMessageImpl(const std::string& file, int lineno, const std::string& message) {
    if ((file == "") && (lineno == 0)) {
      // dump simplified debug message
      std::cout << "Debug: ";
      std::vector<std::string> msg_lines = MrvlSplitString(message, '\n');
      size_t idx = 0;
      for (auto& line : msg_lines) {
        if (idx == 0) {
          std::cout << line << std::endl;
        } else {
          std::cout << " -- : " << line << std::endl;
        }
        idx++;
      }
    } else {
      // use TVM default Log implementation
      ::tvm::runtime::detail::LogMessage(file, lineno, TVM_LOG_LEVEL_INFO).stream() << message;
    }
  }

 private:
  std::string file_;
  int lineno_;
  std::ostringstream stream_;
};
//////////

std::string astext_line_dump(const std::string& content, bool dump_all = false,
                             size_t rm_ending_comment_lines = 4) {
  // Get content into string stream
  std::stringstream content_stream(content);
  std::string str_buffer;
  std::vector<std::string> split_content;

  // Tokenizing the content stream w.r.t newline '\n' and form the split_content vector
  while (getline(content_stream, str_buffer, '\n')) split_content.push_back(str_buffer);

  assert(split_content.size() > 0);
  size_t end_line_idx = split_content.size() - 1;
  if (split_content[end_line_idx] == " */") {
    assert(end_line_idx >= rm_ending_comment_lines);
    end_line_idx -= rm_ending_comment_lines;
  }
  size_t start_idx = dump_all ? 0 : end_line_idx;
  std::stringstream buffer;
  for (size_t idx = start_idx; idx <= end_line_idx; idx++) {
    if (idx == end_line_idx) {
      buffer << split_content[idx];
    } else {
      buffer << split_content[idx] << std::endl;
    }
  }
  return buffer.str();
}

namespace tvm {
namespace relay {

static std::deque<v_info> saved_stack;
static void ShowPartialStackEntries(const std::deque<v_info>& stack, const std::string& header,
                                    const std::string& indent, size_t entries_to_show = 7) {
  if (saved_stack.size() == stack.size()) {
    bool same_stack = true;
    for (size_t idx = 0; idx < saved_stack.size(); idx++) {
      std::string old_expr_str = astext_line_dump(AsText(saved_stack[idx].node, false));
      std::string new_expr_str = astext_line_dump(AsText(stack[idx].node, false));
      if (old_expr_str != new_expr_str) {
        same_stack = false;
        break;
      }
    }
    if (same_stack) return;
  }
  saved_stack = stack;
  MRVLOG(INFO) << indent << header << " " << saved_stack.size() << " (show first "
               << entries_to_show << ") - saved_stack.size: " << saved_stack.size()
               << " new stack.size: " << stack.size();
  for (size_t idx = 0; (idx < saved_stack.size()) && (idx < entries_to_show); idx++) {
    MRVLOG(INFO) << indent << "- stack[" << idx
                 << "]: " << astext_line_dump(AsText(saved_stack[idx].node, false));
  }
}

/*!
 * \brief A function to iteratively traverse dataflow regions of a graph
 *
 * MrvlExpandDataflow manually manages a stack and performs DFS to determine the processing
 * order of nodes in an input graph.
 *
 * By default fexpand_expr implemented in a way that if it finds a dataflow node (Call, Tuple,
 * TupleGetItem), it checks if the arguments to that node need to be processed via fcheck_visited.
 * If so, the function pushes those arguments to the stack and continues iteratively to process
 * the top of the stack. When it finds a node that doesn't match the dataflow types, or a node who's
 * inputs have all been processed, it visits the current leaf via fvisit_leaf.
 *
 * This function should be used internally to other classes to implement mixed-mode traversals. The
 * expectation is that fvisit_leaf will perform recursive analysis within mixed-mode traversal if it
 * hits a non-dataflow node.
 *
 * fcheck_visited, fvisit_leaf and fexpand_expr are templated to encourage reusing.
 */
template <typename FCheckVisited, typename FVisitLeaf, typename FExpandExpr>
void MrvlExpandDataflow(Expr expr, FCheckVisited fcheck_visited, FVisitLeaf fvisit_leaf,
                        FExpandExpr fexpand_expr, bool debug = false) {
  std::deque<v_info> stack;
  auto fpush_to_stack = [&fcheck_visited, &stack, debug](const Expr& expr) {
    if (!fcheck_visited(expr)) {
      stack.emplace_front(v_info(expr));
    }
  };

  fpush_to_stack(expr);
  std::string header = "fpush_to_stack().size()";
  std::string indent = "    ";
  if (debug) ShowPartialStackEntries(stack, header, indent);
  while (stack.size() > 0) {
    v_info* front = &stack.front();
    if (fcheck_visited(front->node)) {
      stack.pop_front();
      if (debug) MRVLOG(INFO) << "    pop stack ";
    } else if (front->children_expanded) {
      if (debug) {
        MRVLOG(INFO) << "    expanding to leaf";
      }
      fvisit_leaf(front->node);
      // TODO(d-smirnov): this is for compatibility with current
      //                  implementation of MrvlMixedModeVisitor
      stack.pop_front();
      if (debug) MRVLOG(INFO) << "    pop stack ";
    } else {
      front->children_expanded = true;
      for (auto e : fexpand_expr(front->node)) {
        fpush_to_stack(e);
      }
      if (debug) ShowPartialStackEntries(stack, header, indent);
    }
  }
}

template <typename FCheckVisited, typename FVisitLeaf>
void MrvlExpandDataflow(Expr expr, FCheckVisited fcheck_visited, FVisitLeaf fvisit_leaf,
                        bool debug = false) {
  auto fexpand_expr = [debug](const Expr& expr) {
    std::vector<Expr> result;
    if (const CallNode* op = expr.as<CallNode>()) {
      if (op->op == Op::Get("call_lowered")) {
        // Ignore the intermediate tuple since this is purely a calling-convention detail
        const auto* tuple_args = op->args[1].as<TupleNode>();
        ICHECK(tuple_args)
            << "Expected second arg to call_lowered to be a Tuple of input arguments.";
        if (debug) {
          MRVLOG(INFO) << "    - call_lowered found " << tuple_args->fields.size()
                       << " tuple fields, a tuple, & an op";
        }
        for (auto it = tuple_args->fields.rbegin(); it != tuple_args->fields.rend(); ++it) {
          result.push_back(*it);
        }
        result.push_back(op->args[0]);
      } else {
        if (debug) MRVLOG(INFO) << "    - CallNode found " << op->args.size() << " args & an op";
        for (auto it = op->args.rbegin(); it != op->args.rend(); ++it) {
          result.push_back(*it);
        }
      }
      result.push_back(op->op);
    } else if (const TupleNode* op = expr.as<TupleNode>()) {
      if (debug) {
        MRVLOG(INFO) << "    - found " << op->fields.size() << " tuple-node fields";
      }
      for (auto it = op->fields.rbegin(); it != op->fields.rend(); ++it) {
        result.push_back(*it);
      }
    } else if (const TupleGetItemNode* op = expr.as<TupleGetItemNode>()) {
      if (debug) MRVLOG(INFO) << "    - found tuple";
      result.push_back(op->tuple);
    }
    return result;
  };
  MrvlExpandDataflow(expr, fcheck_visited, fvisit_leaf, fexpand_expr, debug);
}

/*!
 * \brief A wrapper around ExprFunctor which functionally updates the AST.
 *
 * MrvlExprMutator treats Expr as dataflow graph, and only Mutate each Expr once.
 * The mutated results are memoized in a map and reused so that
 * local transformation on the dataflow preserves the graph structure.
 */
class MrvlExprMutator : public ::tvm::relay::ExprFunctor<Expr(const Expr&)> {
 public:
  explicit MrvlExprMutator(bool debug = false) : debug_(debug) {}
  /*!
   * \brief Mutate is alias for VisitExpr
   * \return expr.
   */
  Expr Mutate(const Expr& expr) {
    if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
    return this->VisitExpr(expr);
  }
  Expr VisitExpr(const Expr& expr) override;
  Expr VisitExpr_(const VarNode* op) override;
  Expr VisitExpr_(const ConstantNode* op) override;
  Expr VisitExpr_(const GlobalVarNode* op) override;
  Expr VisitExpr_(const OpNode* op) override;
  Expr VisitExpr_(const TupleNode* op) override;
  Expr VisitExpr_(const FunctionNode* op) override;
  Expr VisitExpr_(const CallNode* call_node) override;
  Expr VisitExpr_(const LetNode* op) override;
  Expr VisitExpr_(const IfNode* op) override;
  Expr VisitExpr_(const TupleGetItemNode* op) override;
  Expr VisitExpr_(const RefCreateNode* op) override;
  Expr VisitExpr_(const RefReadNode* op) override;
  Expr VisitExpr_(const RefWriteNode* op) override;
  Expr VisitExpr_(const ConstructorNode* op) override;
  Expr VisitExpr_(const MatchNode* op) override;

  /*!
   * \brief Used to visit the types inside of expressions.
   *
   * Can be overloaded to transform the types in arbitrary
   * ways, one way would be to define a sub-class of type
   * visitor for types which transform them appropriately.
   */
  virtual Type VisitType(const Type& t);
  virtual Clause VisitClause(const Clause& c);
  virtual Pattern VisitPattern(const Pattern& c);

 protected:
  /*! \brief Internal map used for memoization. */
  std::unordered_map<Expr, Expr, ObjectPtrHash, ObjectPtrEqual> memo_;
  bool debug_{false};
};

Expr MrvlExprMutator::VisitExpr(const Expr& expr) {
  auto it = this->memo_.find(expr);
  if (it != this->memo_.end()) {
    return it->second;
  } else {
    Expr new_expr = ExprFunctor::VisitExpr(expr);
    if (debug_) {
      MRVLOG(INFO) << "A memo_[orig]: " << astext_line_dump(AsText(expr, false));
      MRVLOG(INFO) << "A memo_[]=new: " << astext_line_dump(AsText(new_expr, false));
    }
    memo_[expr] = new_expr;
    return new_expr;
  }
}

Expr MrvlExprMutator::VisitExpr_(const VarNode* var_node) {
  if (debug_) {
    MRVLOG(INFO) << __PRETTY_FUNCTION__ << "\n      "
                 << astext_line_dump(AsText(GetRef<Var>(var_node), false));
  }
  Type type_annotation = var_node->type_annotation;
  if (var_node->type_annotation.defined()) {
    type_annotation = this->VisitType(var_node->type_annotation);
  }
  return WithFields(GetRef<Var>(var_node), var_node->vid, type_annotation);
}

Expr MrvlExprMutator::VisitExpr_(const ConstantNode* op) {
  if (debug_) {
    MRVLOG(INFO) << __PRETTY_FUNCTION__ << "\n      "
                 << astext_line_dump(AsText(GetRef<Constant>(op), false));
  }
  return GetRef<Expr>(op);
}

Expr MrvlExprMutator::VisitExpr_(const GlobalVarNode* op) {
  if (debug_) {
    MRVLOG(INFO) << __PRETTY_FUNCTION__ << "\n      "
                 << astext_line_dump(AsText(GetRef<GlobalVar>(op), false));
  }
  return GetRef<Expr>(op);
}

Expr MrvlExprMutator::VisitExpr_(const OpNode* op) {
  if (debug_) {
    MRVLOG(INFO) << __PRETTY_FUNCTION__ << "\n      "
                 << astext_line_dump(AsText(GetRef<Op>(op), false));
  }
  return GetRef<Expr>(op);
}

Expr MrvlExprMutator::VisitExpr_(const TupleNode* tuple_node) {
  if (debug_) {
    MRVLOG(INFO) << __PRETTY_FUNCTION__ << "\n      "
                 << astext_line_dump(AsText(GetRef<Tuple>(tuple_node), false));
  }
  tvm::Array<Expr> fields;
  fields.reserve(tuple_node->fields.size());

  for (auto field : tuple_node->fields) {
    auto new_field = this->Mutate(field);
    fields.push_back(new_field);
  }
  return WithFields(GetRef<Tuple>(tuple_node), fields);
}

Expr MrvlExprMutator::VisitExpr_(const FunctionNode* func_node) {
  if (debug_) {
    MRVLOG(INFO) << __PRETTY_FUNCTION__ << "\n      "
                 << astext_line_dump(AsText(GetRef<Function>(func_node), false));
  }
  tvm::Array<TypeVar> ty_params;

  for (auto ty_param : func_node->type_params) {
    TypeVar new_ty_param = Downcast<TypeVar>(VisitType(ty_param));
    ty_params.push_back(new_ty_param);
  }

  tvm::Array<Var> params;
  for (auto param : func_node->params) {
    Var new_param = Downcast<Var>(this->Mutate(param));
    params.push_back(new_param);
  }

  auto ret_type = this->VisitType(func_node->ret_type);
  auto body = this->Mutate(func_node->body);

  return WithFields(GetRef<Function>(func_node), params, body, ret_type, ty_params);
}

Expr MrvlExprMutator::VisitExpr_(const CallNode* call_node) {
  if (debug_) {
    MRVLOG(INFO) << __PRETTY_FUNCTION__ << "\n      "
                 << astext_line_dump(AsText(GetRef<Call>(call_node), false));
  }
  auto new_op = this->Mutate(call_node->op);

  tvm::Array<Type> ty_args;
  ty_args.reserve(call_node->type_args.size());

  for (auto ty_arg : call_node->type_args) {
    auto new_ty_arg = this->VisitType(ty_arg);
    ty_args.push_back(new_ty_arg);
  }

  tvm::Array<Expr> call_args;
  call_args.reserve(call_node->args.size());
  for (auto arg : call_node->args) {
    auto new_arg = this->Mutate(arg);
    call_args.push_back(new_arg);
  }

  return WithFields(GetRef<Call>(call_node), new_op, call_args, {}, ty_args);
}

Expr MrvlExprMutator::VisitExpr_(const LetNode* let_node) {
  Var var = Downcast<Var>(this->Mutate(let_node->var));
  auto value = this->Mutate(let_node->value);
  auto body = this->Mutate(let_node->body);

  return WithFields(GetRef<Let>(let_node), var, value, body);
}

Expr MrvlExprMutator::VisitExpr_(const IfNode* if_node) {
  auto cond = this->Mutate(if_node->cond);
  auto true_b = this->Mutate(if_node->true_branch);
  auto false_b = this->Mutate(if_node->false_branch);

  return WithFields(GetRef<If>(if_node), cond, true_b, false_b);
}

Expr MrvlExprMutator::VisitExpr_(const TupleGetItemNode* get_item) {
  if (debug_) {
    MRVLOG(INFO) << __PRETTY_FUNCTION__ << " "
                 << astext_line_dump(AsText(GetRef<TupleGetItem>(get_item), false));
  }
  Expr tuple = this->Mutate(get_item->tuple);
  return WithFields(GetRef<TupleGetItem>(get_item), tuple);
}

Expr MrvlExprMutator::VisitExpr_(const RefCreateNode* ref_create) {
  Expr value = this->Mutate(ref_create->value);
  return WithFields(GetRef<RefCreate>(ref_create), value);
}

Expr MrvlExprMutator::VisitExpr_(const RefReadNode* ref_read) {
  Expr ref = this->Mutate(ref_read->ref);
  return WithFields(GetRef<RefRead>(ref_read), ref);
}

Expr MrvlExprMutator::VisitExpr_(const RefWriteNode* ref_write) {
  Expr ref = this->Mutate(ref_write->ref);
  Expr value = this->Mutate(ref_write->value);
  return WithFields(GetRef<RefWrite>(ref_write), ref, value);
}

Expr MrvlExprMutator::VisitExpr_(const ConstructorNode* c) {
  if (debug_) {
    MRVLOG(INFO) << __PRETTY_FUNCTION__ << " "
                 << astext_line_dump(AsText(GetRef<Constructor>(c), false));
  }
  return GetRef<Expr>(c);
}

Expr MrvlExprMutator::VisitExpr_(const MatchNode* match_node) {
  Array<Clause> clauses;
  for (const Clause& p : match_node->clauses) {
    clauses.push_back(VisitClause(p));
  }
  Expr data = Mutate(match_node->data);

  return WithFields(GetRef<Match>(match_node), data, clauses);
}

Clause MrvlExprMutator::VisitClause(const Clause& clause) {
  Pattern lhs = VisitPattern(clause->lhs);
  Expr rhs = Mutate(clause->rhs);
  return WithFields(clause, lhs, rhs);
}

Pattern MrvlExprMutator::VisitPattern(const Pattern& p) { return p; }

Type MrvlExprMutator::VisitType(const Type& t) { return t; }

class MrvlMixedModeVisitor : public ::tvm::relay::ExprVisitor {
 public:
  using ::tvm::relay::ExprFunctor<void(const Expr& n)>::VisitExpr_;

  /*! \brief The constructor of MrvlMixedModeVisitor
   *  \param visit_limit The number of times to allow visitation to a node. Usually 1, ocassionally
   * higher (i.e., 2 for dead code elimiation), limited to 10 as a sanity check.
   */
  explicit MrvlMixedModeVisitor(int visit_limit = 1, bool debug = false);

  using ExprVisitor::VisitExpr_;

  /*!
   * \brief VisitExpr is finalized to preserve call expansion of dataflow regions
   */
  void VisitExpr(const Expr& expr) final;
  void VisitExpr_(const CallNode* op) override;
  void VisitExpr_(const TupleNode* op) override;
  void VisitExpr_(const TupleGetItemNode* op) override;

 protected:
  /*!
   * \brief A function to apply when reaching a leaf of the graph non-recursively
   */
  virtual void VisitLeaf(const Expr& expr);
  /*!
   * \brief A function to determine if an expression has already been visited or needs to be
   * re-visited
   */
  virtual bool CheckVisited(const Expr& expr);
  /*!
   * \brief The max number of times to visit a node
   */
  size_t visit_limit_;
  bool debug_{false};
};

MrvlMixedModeVisitor::MrvlMixedModeVisitor(int visit_limit, bool debug) {
  ICHECK(visit_limit > 0) << "Dataflow visit limit must be greater than 0";
  ICHECK(visit_limit < 10) << "Dataflow visit limit must be less than 10";
  visit_limit_ = visit_limit;
  debug_ = debug;
}

void MrvlMixedModeVisitor::VisitLeaf(const Expr& expr) {
  if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
  if (visit_counter_[expr.get()] < visit_limit_) {
    if (debug_) MRVLOG(INFO) << "call ExprFunctor::VisitExpr(expr)";
    ExprFunctor::VisitExpr(expr);
  }
  visit_counter_[expr.get()]++;
}

bool MrvlMixedModeVisitor::CheckVisited(const Expr& expr) {
  bool ret_val;
  if (visit_counter_[expr.get()] < visit_limit_) {
    ret_val = false;
  } else {
    visit_counter_[expr.get()]++;
    ret_val = true;
  }
  if (false) MRVLOG(INFO) << __PRETTY_FUNCTION__ << " return " << ret_val;
  return ret_val;
}

void MrvlMixedModeVisitor::VisitExpr(const Expr& expr) {
  if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
  auto fcheck_visited = [this](const Expr& expr) { return this->CheckVisited(expr); };
  auto fvisit_leaf = [this](const Expr& expr) { return this->VisitLeaf(expr); };
  if (visit_counter_[expr.get()] < visit_limit_) {
    MrvlExpandDataflow(expr, fcheck_visited, fvisit_leaf, debug_);
  }
}

// Overwrite the VisitExpr so we don't recurse for dataflow nodes
void MrvlMixedModeVisitor::VisitExpr_(const CallNode* op) {}

// Overwrite the VisitExpr so we don't recurse for dataflow nodes
void MrvlMixedModeVisitor::VisitExpr_(const TupleNode* op) {}

// Overwrite the VisitExpr so we don't recurse for dataflow nodes
void MrvlMixedModeVisitor::VisitExpr_(const TupleGetItemNode* op) {}

class MrvlDefuseOpsMutator : public MrvlExprMutator {
 public:
  explicit MrvlDefuseOpsMutator(bool debug = false) : MrvlExprMutator(debug) {}

  class FuncBodyMutator : public MrvlExprMutator {
   public:
    explicit FuncBodyMutator(std::unordered_map<std::string, Expr> args, bool debug = false)
        : MrvlExprMutator(debug), name_to_args_(std::move(args)) {
      if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
    }

    Expr VisitExpr_(const VarNode* n) {
      if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
      return name_to_args_[n->name_hint()];
    }

   private:
    std::unordered_map<std::string, Expr> name_to_args_;
  };

  Expr VisitExpr_(const CallNode* n) {
    if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
    auto new_n = MrvlExprMutator::VisitExpr_(n);

    if (const auto* call = new_n.as<CallNode>()) {
      if (const auto* func = call->op.as<FunctionNode>()) {
        std::unordered_map<std::string, Expr> name_to_args;
        for (size_t i = 0; i < func->params.size(); ++i) {
          const std::string& pname = func->params[i]->name_hint();
          ICHECK(name_to_args.cend() == name_to_args.find(pname))
              << "Found multiple parameters share the same variable name `" << pname
              << "` which introduces uncertainty in DefuseOps pass";
          name_to_args[pname] = call->args[i];
        }
        return FuncBodyMutator(std::move(name_to_args)).Mutate(func->body);
      }
    }
    return new_n;
  }
};

Expr MrvlDefuseOps(const Expr& expr, bool debug = false) {
  if (debug) MRVLOG(INFO) << __PRETTY_FUNCTION__;
  auto mutator = MrvlDefuseOpsMutator(debug);
  return mutator.Mutate(expr);
}

namespace transform {

Pass MrvlDefuseOps() {
  runtime::TypedPackedFunc<Function(Function, IRModule, PassContext)> pass_func =
      [=](Function f, IRModule m, PassContext pc) {
        bool debug = true;
        return Downcast<Function>(MrvlDefuseOps(f, debug));
      };
  return CreateFunctionPass(pass_func, 3, "MrvlDefuseOps", {"InferType"});
}

}  // namespace transform

// Cache the static compiler_begin annotation op to reduce registry lookup overhead
inline const Op& MrvlCompilerBeginOp() {
  static auto op = Op::Get("annotation.compiler_begin");
  return op;
}

// Cache the static compiler_end annotation op to reduce registry lookup overhead
inline const Op& MrvlCompilerEndOp() {
  static auto op = Op::Get("annotation.compiler_end");
  return op;
}

/*! \brief A non-iterating Expression Rewriter
 *
 *  MrvlExprRewriter provides a Rewrite interface for modifying graphs in Post-DFS order.
 *
 * The expectation is that MrvlExprRewriter objects will be passed to MrvlPostOrderRewrite, which
 * will non-recursively unroll the graph and call Rewriting on inputs. It will then pass the
 * original node, called `pre`, and a node recreated with any alterned inputs, called `post`, to
 * the MrvlExprRewriter. The MrvlExprRewriter can then use the information in those two nodes to do
 * more complex graph rewriting.
 */
class MrvlExprRewriter {
 private:
  using TSelf = MrvlExprRewriter;
  using FType = tvm::NodeFunctor<Expr(const ObjectRef& n, TSelf* self, const Expr& post)>;

 public:
  explicit MrvlExprRewriter(bool debug = false) : debug_(debug) {}
  /*! \brief virtual destructor */
  virtual ~MrvlExprRewriter() {}
  /*!
   * \brief Same as call.
   * \param pre The expression node before rewriting.
   * \param post The expression node with rewritten inputs.
   * \return The result of the call
   */
  Expr operator()(const Expr& pre, const Expr& post) { return Rewrite(pre, post); }
  /*!
   * \brief The functor call.
   * \param pre The expression node before rewriting.
   * \param post The expression node with rewritten inputs.
   * \return The result of the call
   */
  virtual Expr Rewrite(const Expr& pre, const Expr& post) {
    ICHECK(pre.defined());
    static FType vtable = InitVTable();
    return vtable(pre, this, post);
  }
  // Functions that can be overriden by subclass, should not recurse
  virtual Expr Rewrite_(const VarNode* pre, const Expr& post) {
    if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
    return post;
  }
  virtual Expr Rewrite_(const GlobalVarNode* pre, const Expr& post) {
    if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
    return post;
  }
  virtual Expr Rewrite_(const ConstantNode* pre, const Expr& post) {
    if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
    return post;
  }
  virtual Expr Rewrite_(const TupleNode* pre, const Expr& post) {
    if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
    return post;
  }
  virtual Expr Rewrite_(const FunctionNode* pre, const Expr& post) {
    if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
    return post;
  }
  virtual Expr Rewrite_(const CallNode* pre, const Expr& post) {
    if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
    return post;
  }
  virtual Expr Rewrite_(const LetNode* pre, const Expr& post) {
    if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
    return post;
  }
  virtual Expr Rewrite_(const IfNode* pre, const Expr& post) {
    if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
    return post;
  }
  virtual Expr Rewrite_(const OpNode* pre, const Expr& post) {
    if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
    return post;
  }
  virtual Expr Rewrite_(const TupleGetItemNode* pre, const Expr& post) {
    if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
    return post;
  }
  virtual Expr Rewrite_(const RefCreateNode* pre, const Expr& post) {
    if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
    return post;
  }
  virtual Expr Rewrite_(const RefReadNode* pre, const Expr& post) {
    if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
    return post;
  }
  virtual Expr Rewrite_(const RefWriteNode* pre, const Expr& post) {
    if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
    return post;
  }
  virtual Expr Rewrite_(const ConstructorNode* pre, const Expr& post) {
    if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
    return post;
  }
  virtual Expr Rewrite_(const MatchNode* pre, const Expr& post) {
    if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
    return post;
  }

 protected:
  bool debug_{false};

 private:
  // initialize the vtable.
  static FType InitVTable() {
    FType vtable;
    // Set dispatch
    vtable.template set_dispatch<ConstantNode>(
        [](const ObjectRef& n, TSelf* self, const Expr& post) {
          return self->Rewrite_(static_cast<const ConstantNode*>(n.get()), post);
        });
    vtable.template set_dispatch<TupleNode>([](const ObjectRef& n, TSelf* self, const Expr& post) {
      return self->Rewrite_(static_cast<const TupleNode*>(n.get()), post);
    });
    vtable.template set_dispatch<VarNode>([](const ObjectRef& n, TSelf* self, const Expr& post) {
      return self->Rewrite_(static_cast<const VarNode*>(n.get()), post);
    });
    vtable.template set_dispatch<GlobalVarNode>(
        [](const ObjectRef& n, TSelf* self, const Expr& post) {
          return self->Rewrite_(static_cast<const GlobalVarNode*>(n.get()), post);
        });
    vtable.template set_dispatch<FunctionNode>(
        [](const ObjectRef& n, TSelf* self, const Expr& post) {
          return self->Rewrite_(static_cast<const FunctionNode*>(n.get()), post);
        });
    vtable.template set_dispatch<CallNode>([](const ObjectRef& n, TSelf* self, const Expr& post) {
      return self->Rewrite_(static_cast<const CallNode*>(n.get()), post);
    });
    vtable.template set_dispatch<LetNode>([](const ObjectRef& n, TSelf* self, const Expr& post) {
      return self->Rewrite_(static_cast<const LetNode*>(n.get()), post);
    });
    vtable.template set_dispatch<IfNode>([](const ObjectRef& n, TSelf* self, const Expr& post) {
      return self->Rewrite_(static_cast<const IfNode*>(n.get()), post);
    });
    vtable.template set_dispatch<OpNode>([](const ObjectRef& n, TSelf* self, const Expr& post) {
      return self->Rewrite_(static_cast<const OpNode*>(n.get()), post);
    });
    vtable.template set_dispatch<TupleGetItemNode>(
        [](const ObjectRef& n, TSelf* self, const Expr& post) {
          return self->Rewrite_(static_cast<const TupleGetItemNode*>(n.get()), post);
        });
    vtable.template set_dispatch<RefCreateNode>(
        [](const ObjectRef& n, TSelf* self, const Expr& post) {
          return self->Rewrite_(static_cast<const RefCreateNode*>(n.get()), post);
        });
    vtable.template set_dispatch<RefReadNode>(
        [](const ObjectRef& n, TSelf* self, const Expr& post) {
          return self->Rewrite_(static_cast<const RefReadNode*>(n.get()), post);
        });
    vtable.template set_dispatch<RefWriteNode>(
        [](const ObjectRef& n, TSelf* self, const Expr& post) {
          return self->Rewrite_(static_cast<const RefWriteNode*>(n.get()), post);
        });
    vtable.template set_dispatch<ConstructorNode>(
        [](const ObjectRef& n, TSelf* self, const Expr& post) {
          return self->Rewrite_(static_cast<const ConstructorNode*>(n.get()), post);
        });
    vtable.template set_dispatch<MatchNode>([](const ObjectRef& n, TSelf* self, const Expr& post) {
      return self->Rewrite_(static_cast<const MatchNode*>(n.get()), post);
    });
    return vtable;
  }
};

/*! \brief Non-recursive DFS Graph Traversal for Custom Rewriting Passes
 *
 * MrvlMixedModeMutator treats Expr as dataflow graph, and only Rewrites each Expr once.
 * The mutated results are memoized in a map and reused so that
 * local transformation on the dataflow preserves the graph structure.
 *
 * MrvlMixedModeMutator provides the same recursive API as MrvlExprMutator, and uses
 * recursion to traverse most forms of the IR, but under the hood it expands nested dataflow regions
 * of the graph and processes them iteratatively to prevent stack overflows
 *
 * Uses Rewrite_ API of MrvlExprRewriter for a cleaner split between recrusive and non-recursive
 * behavior.
 */
class MrvlMixedModeMutator : public MrvlExprMutator {
 public:
  using ::tvm::relay::ExprFunctor<Expr(const Expr&)>::VisitExpr_;

  explicit MrvlMixedModeMutator(bool pre = false, bool debug = false)
      : MrvlExprMutator(debug), pre_{pre} {
    if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
  };
  Expr VisitExpr(const Expr& expr) final;

  virtual Expr DispatchVisitExpr(const Expr& expr);
  Expr VisitExpr_(const TupleNode* op) final {
    if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
    return Rewrite(op);
  };
  Expr VisitExpr_(const CallNode* call_node) final {
    if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
    return Rewrite(call_node);
  };
  Expr VisitExpr_(const TupleGetItemNode* op) final {
    if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
    return Rewrite(op);
  };
  /*!
   *  \brief Users should override Rewrite_ methods to implement their pass. Rewrite_ functions will
   * be able to rewrite the op only with data about the original node `pre` and the same node with
   * modified inputs `post` and should not recurse.
   *
   * \param pre The expression node before rewriting.
   * \param post The expression with rewritten inputs.
   */
  virtual Expr Rewrite_(const TupleNode* pre, const Expr& post) {
    if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
    return post;
  }
  virtual Expr Rewrite_(const CallNode* pre, const Expr& post) {
    if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
    return post;
  }
  virtual Expr Rewrite_(const TupleGetItemNode* pre, const Expr& post) {
    if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
    return post;
  }

 protected:
  bool pre_;
  /*! \brief Implement Rewrite API by calling MrvlExprMutator's VisitExpr_(op) to get a `post`
   * node with changed inputs.
   */
  template <typename T>
  Expr Rewrite(const T* op) {
    if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
    Expr post = MrvlExprMutator::VisitExpr_(op);
    return Rewrite_(op, post);
  }

  virtual void VisitLeaf(const Expr& expr);
  virtual bool CheckVisited(const Expr& expr);
};

void MrvlMixedModeMutator::VisitLeaf(const Expr& expr) {
  if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
  if (!memo_.count(expr)) {
    Expr ret = this->DispatchVisitExpr(expr);
    if (debug_) {
      MRVLOG(INFO) << "B memo_[orig]: " << astext_line_dump(AsText(expr, false));
      MRVLOG(INFO) << "B memo_[]=new: " << astext_line_dump(AsText(ret, false));
    }
    memo_[expr] = ret;
  }
}

bool MrvlMixedModeMutator::CheckVisited(const Expr& expr) {
  bool ret_val;
  if (memo_.count(expr)) {
    ret_val = true;
  } else {
    ret_val = false;
  }
  if (false) {
    MRVLOG(INFO) << __PRETTY_FUNCTION__ << " return " << ret_val;
  }
  return ret_val;
}

Expr MrvlMixedModeMutator::DispatchVisitExpr(const Expr& expr) {
  if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__ << " " << astext_line_dump(AsText(expr, false));
  return MrvlExprMutator::VisitExpr(expr);
}

Expr MrvlMixedModeMutator::VisitExpr(const Expr& expr) {
  if (debug_) {
    MRVLOG(INFO) << __PRETTY_FUNCTION__ << "\n      " << astext_line_dump(AsText(expr, false));
  }
  auto fcheck_visited = [this](const Expr& expr) { return this->CheckVisited(expr); };
  auto fvisit_leaf = [this](const Expr& expr) { return this->VisitLeaf(expr); };
  if (memo_.count(expr)) {
    return memo_[expr];
  } else {
    MrvlExpandDataflow(expr, fcheck_visited, fvisit_leaf, debug_);
    return memo_[expr];
  }
}

void MrvlExpandANormalForm(const LetNode* op, std::function<void(const LetNode*)> pre_visit,
                           std::function<void(const LetNode*)> post_visit, bool debug = false) {
  if (debug) MRVLOG(INFO) << __PRETTY_FUNCTION__;
  std::stack<const LetNode*> stack;
  stack.push(op);
  bool is_anormal = true;
  while (is_anormal) {
    const LetNode* current_op = stack.top();
    pre_visit(current_op);
    if (const LetNode* new_op = current_op->body.as<LetNode>()) {
      stack.push(new_op);
    } else {
      is_anormal = false;
    }
  }
  while (stack.size()) {
    const LetNode* current_op = stack.top();
    stack.pop();
    post_visit(current_op);
  }
}

class MrvlPostOrderRewriter : public MrvlMixedModeMutator {
 public:
  explicit MrvlPostOrderRewriter(MrvlExprRewriter* rewriter, bool debug = false)
      : MrvlMixedModeMutator(false,  // pre = false
                             debug),
        rewriter_(rewriter) {}

  Expr DispatchVisitExpr(const Expr& expr) final {
    if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
    auto post = ExprFunctor::VisitExpr(expr);
    return rewriter_->Rewrite(expr, post);
  }

  using MrvlMixedModeMutator::VisitExpr_;

  Expr VisitExpr_(const LetNode* node) final {
    if (false) MRVLOG(INFO) << __PRETTY_FUNCTION__;
    auto pre_visit = [this](const LetNode* op) {
      Expr var = this->Mutate(op->var);
      Expr value = this->Mutate(op->value);
    };
    auto post_visit = [this, node](const LetNode* op) {
      Var var = Downcast<Var>(this->Mutate(op->var));
      Expr value = this->Mutate(op->value);
      Expr body = this->Mutate(op->body);
      Expr expr = GetRef<Expr>(op);
      Expr post;
      if (var.same_as(op->var) && value.same_as(op->value) && body.same_as(op->body)) {
        post = expr;
      } else {
        post = Let(var, value, body);
      }
      //  avoid rewriting the first LetNode twice
      if (op == node) {
        this->memo_[expr] = post;
      } else {
        this->memo_[expr] = this->rewriter_->Rewrite(expr, post);
      }
      if (debug_) MRVLOG(INFO) << "C memo_[]=" << astext_line_dump(AsText(memo_[expr], false));
    };
    MrvlExpandANormalForm(node, pre_visit, post_visit, debug_);
    return memo_[GetRef<Expr>(node)];
  }

 protected:
  MrvlExprRewriter* rewriter_;
};

/*! \brief Non-recursive DFS Graph Traversal for Custom Rewriting Passes
 *
 * MrvlPostOrderRewrite does a non-recursive traversal of the graph in Post-DFS order and calls the
 * MrvlExprRewriter's Rewrite functions on nodes once their inputs are rewritten. At each rewrite
 * call,
 * MrvlPostOrderRewrite provides the original node and the node with altered inputs for use by the
 * MrvlExprRewriter.
 */
Expr MrvlPostOrderRewrite(const Expr& expr, MrvlExprRewriter* rewriter, bool debug = false) {
  if (debug) {
    bool dump_all = true;
    MRVLOG(INFO) << __PRETTY_FUNCTION__ << " " << astext_line_dump(AsText(expr, false), dump_all);
  }
  return MrvlPostOrderRewriter(rewriter, debug).VisitExpr(expr);
}

namespace mrvl_regions {

class RegionMerger : public MrvlMixedModeVisitor {
 public:
  explicit RegionMerger(AnnotatedRegionSet regions, bool debug = false)
      : MrvlMixedModeVisitor(1, debug), regions_(regions) {
    MRVLOG(INFO) << __PRETTY_FUNCTION__ << " debug_ " << debug_;
  }

  void VisitExpr_(const CallNode* call) final {
    if (debug_) {
      MRVLOG(INFO) << __PRETTY_FUNCTION__ << " "
                   << astext_line_dump(AsText(GetRef<Call>(call), false));
    }
    if (call->op == MrvlCompilerEndOp()) {
      auto region = regions_->GetRegion(GetRef<Call>(call));

      // Skip this region if it has been merged to the other region.
      if (merged_regions_.find(region->GetID()) != merged_regions_.end()) {
        if (debug_) {
          MRVLOG(INFO) << "    compiler-end-op: merged region (" << region->GetID() << ")";
        }
        return;
      }

      if (mrvl_display_log1) {
        MRVLOG(INFO) << "    compiler-end-op: unmerged region (" << region->GetID() << ")";
      }
      // Check the region target.
      // - can be mrvl == mrvl OR default == default
      auto compiler_attrs = call->attrs.as<CompilerAttrs>();
      ICHECK_EQ(region->GetTarget(), compiler_attrs->compiler);
      ICHECK((region->GetTarget() == "mrvl") || (region->GetTarget() == "default"))
          << "Mrvl-Compiler-Error::" << region->GetTarget()
          << " target is not supported (only 'mrvl' and 'default' are supported)";

      // Visit the unmerged parent regions.
      for (const auto& arg : region->GetInputs()) {
        // Region inputs must be begin annotation, and the region of
        // the begin annotation's argument is the parent region.
        auto begin = Downcast<Call>(arg);
        ICHECK_EQ(begin->op, MrvlCompilerBeginOp());
        auto parent_region = regions_->GetRegion(begin->args[0]);

        // Skip this region if it has been merged.
        if (!parent_region.defined()) {
          continue;
        } else if (merged_regions_.find(parent_region->GetID()) == merged_regions_.end()) {
          VisitExpr(begin->args[0]);
        }
      }

      // Collect unmerged parent regions.
      std::unordered_set<AnnotatedRegion, ObjectPtrHash, ObjectPtrEqual> mergeable_regions;
      for (const auto& arg : region->GetInputs()) {
        auto begin = Downcast<Call>(arg);
        ICHECK_EQ(begin->op, MrvlCompilerBeginOp());
        auto parent_region = regions_->GetRegion(begin->args[0]);
        if (parent_region.defined()) {
          mergeable_regions.insert(parent_region);
        }
      }

      // Propogate all the parent restrictions to the current region.
      auto& region_restrictions = region_restrictions_[region->GetID()];
      for (const auto& parent_region : mergeable_regions) {
        auto parent_restrictions = region_restrictions_[parent_region->GetID()];
        region_restrictions.insert(parent_restrictions.begin(), parent_restrictions.end());
      }

      for (const auto& parent_region : mergeable_regions) {
        // Skip the parent region with a different target.
        if (parent_region->GetTarget() != compiler_attrs->compiler) {
          region_restrictions.insert(parent_region->GetID());
          if (debug_) {
            MRVLOG(INFO) << "    parent region: target " << parent_region->GetTarget()
                         << " != compiler " << compiler_attrs->compiler << " name "
                         << parent_region->GetName();
          }
          continue;
        }

        // Skip the parent region if it is in the restriction set.
        if (region_restrictions.find(parent_region->GetID()) != region_restrictions.end()) {
          continue;
        }

        // Merge the parent region to the current one.
        regions_->MergeRegions(parent_region, region);
        if (debug_) {
          MRVLOG(INFO) << "    merge parent region";
        }

        // Replace the parent region ID with the current region for all
        // other regions' restriction sets.
        for (const auto& r : regions_) {
          auto& restrictions = region_restrictions_[r->GetID()];
          if (restrictions.find(parent_region->GetID()) != restrictions.end()) {
            restrictions.erase(parent_region->GetID());
            restrictions.insert(region->GetID());
          }
        }
      }
      merged_regions_.insert(region->GetID());
    }
  }

 private:
  AnnotatedRegionSet regions_;
  std::unordered_set<int> merged_regions_;
  std::unordered_map<int, std::unordered_set<int>> region_restrictions_;
};

class MrvlMergeAnnotations : public MrvlExprRewriter {
 public:
  explicit MrvlMergeAnnotations(AnnotatedRegionSet regions, bool debug = false)
      : MrvlExprRewriter(debug), regions_(regions), debug_(debug) {}

  Expr Rewrite_(const CallNode* call, const Expr& post) final {
    if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
    // Merge annotations which are now internal to a region.
    // This happens if we see a compiler begin next to a
    // compiler end and they're both in the same region.
    if (call->op == MrvlCompilerBeginOp() && call->args[0]->IsInstance<CallNode>()) {
      auto arg = Downcast<Call>(call->args[0]);
      if (arg->op == MrvlCompilerEndOp()) {
        auto region1 = regions_->GetRegion(GetRef<Call>(call));
        auto region2 = regions_->GetRegion(arg);
        if (region1 == region2) {
          if (mrvl_display_log2) {
            MRVLOG(INFO) << " orig call " << astext_line_dump(AsText(GetRef<Call>(call), false));
            MRVLOG(INFO) << " call arg  " << astext_line_dump(AsText(arg, false));
          }

          // %x = compiler_end_op(%m, compiler="target1") <<< the arg
          // %y = compiler_begin_op(%x, compiler="target2") <<< the orig call and the next post
          // - to eliminate both compiler_end_op and compiler_begin_op, we only
          //   need to return %m <==> post->args[0]->args[0]
          auto post_arg = post.as<CallNode>()->args[0];
          auto ret_expr = post_arg.as<CallNode>()->args[0];
          // return back to %m - i.e., skip compiler_end_op() & compiler_begin_op()
          // - since we are following the call graph so:
          // ++ by not returning post, which is %y
          // ++ insted, by returning %m
          // => it means we are skipping compiler_end_op() and compiler_begin_op()
          //    in the new IR graph
          if (mrvl_display_log2) {
            MRVLOG(INFO) << "B ret %m   " << astext_line_dump(AsText(ret_expr, false));
          }
          return ret_expr;
        }
      }
    }

    if (mrvl_display_log2) {
      MRVLOG(INFO) << "A ret post " << astext_line_dump(AsText(post, false));
    }
    return post;
  }

  AnnotatedRegionSet GetRegions() { return regions_; }

 private:
  AnnotatedRegionSet regions_;
  bool debug_{false};
};

class MrvlDefuseRegions : public MrvlExprRewriter {
 public:
  MrvlDefuseRegions(AnnotatedRegionSet regions,
                    const std::unordered_set<int>& to_defuse_mrvl_regions, bool debug = false)
      : MrvlExprRewriter(debug),
        regions_(regions),
        to_defuse_mrvl_regions_(to_defuse_mrvl_regions) {}

  Expr Rewrite_(const CallNode* call, const Expr& post) final {
    if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
    // Merge annotations which are now internal to a region.
    // This happens if we see a compiler begin next to a
    // compiler end and they're both in the same region.
    if (call->op == MrvlCompilerBeginOp() && call->args[0]->IsInstance<CallNode>()) {
      auto arg = Downcast<Call>(call->args[0]);
      if (arg->op == MrvlCompilerEndOp()) {
        auto region1 = regions_->GetRegion(GetRef<Call>(call));
        auto region2 = regions_->GetRegion(arg);
        if (region1 != region2) {
          // %x = compiler_end_op(%m, compiler="target1") <<< the arg
          // %y = compiler_begin_op(%x, compiler="target2") <<< the orig call and the next post
          // where end part and begin part are not the same targets (not belong to the same region)
          // e.g., target1 != target2
          if (to_defuse_mrvl_regions_.find(region1->GetID()) != to_defuse_mrvl_regions_.end()) {
            if (mrvl_display_log2) {
              MRVLOG(INFO) << "found to-be-defused-convert-layout mrvl region[" << region1->GetID()
                           << "] " << astext_line_dump(AsText(GetRef<Call>(call), false));
              for (auto expr : region1->GetNodes()) {
                size_t expr_node_idx = 0;
                const auto* call_node = expr.as<CallNode>();
                assert(expr->IsInstance<CallNode>());
                if (!call_node->op->IsInstance<OpNode>()) {
                  MRVLOG(INFO) << " * fn: " << call_node->op;
                }
                MRVLOG(INFO) << " op-nodes[" << expr_node_idx++ << "] "
                             << astext_line_dump(AsText(expr, false));
              }
            }
            // TODO(Joe):
            // - defuse the whole region
            // - convert layout back to original for fused-conv2d and fused-max_pool2d ops, e.g.:
            //   transform.ConvertLayout({"nn.conv2d": ["NCHW", "OIHW"], "nn.max_pool2d": ["NCHW"]})
          }
        }
      }
    }
    return post;
  }

 private:
  AnnotatedRegionSet regions_;
  std::unordered_set<int> to_defuse_mrvl_regions_;
};

class MrvlConvertLayoutRegions : public MrvlExprRewriter {
 public:
  MrvlConvertLayoutRegions(AnnotatedRegionSet regions,
                           const std::unordered_set<int>& to_defuse_mrvl_regions,
                           bool debug = false)
      : MrvlExprRewriter(debug),
        regions_(regions),
        to_defuse_mrvl_regions_(to_defuse_mrvl_regions) {}

  Expr Rewrite_(const CallNode* call, const Expr& post) final {
    if (debug_) MRVLOG(INFO) << __PRETTY_FUNCTION__;
    // Merge annotations which are now internal to a region.
    // This happens if we see a compiler begin next to a
    // compiler end and they're both in the same region.
    if (call->op == MrvlCompilerBeginOp() && call->args[0]->IsInstance<CallNode>()) {
      auto arg = Downcast<Call>(call->args[0]);
      if (arg->op == MrvlCompilerEndOp()) {
        auto region1 = regions_->GetRegion(GetRef<Call>(call));
        auto region2 = regions_->GetRegion(arg);
        if (region1 != region2) {
          // %x = compiler_end_op(%m, compiler="target1") <<< the arg
          // %y = compiler_begin_op(%x, compiler="target2") <<< the orig call and the next post
          // where end part and begin part are not the same targets (not belong to the same region)
          // e.g., target1 != target2
          if (to_defuse_mrvl_regions_.find(region1->GetID()) != to_defuse_mrvl_regions_.end()) {
            if (mrvl_display_log2) {
              MRVLOG(INFO) << "found to-be-defused-convert-layout mrvl region[" << region1->GetID()
                           << "] " << astext_line_dump(AsText(GetRef<Call>(call), false));
              for (auto expr : region1->GetNodes()) {
                size_t expr_node_idx = 0;
                const auto* call_node = expr.as<CallNode>();
                assert(expr->IsInstance<CallNode>());
                if (!call_node->op->IsInstance<OpNode>()) {
                  MRVLOG(INFO) << " * fn: " << call_node->op;
                }
                MRVLOG(INFO) << " op-nodes[" << expr_node_idx++ << "] "
                             << astext_line_dump(AsText(expr, false));
              }
            }
            // TODO(Joe):
            // - defuse the whole region
            // - convert layout back to original for fused-conv2d and fused-max_pool2d ops, e.g.:
            //   transform.ConvertLayout({"nn.conv2d": ["NCHW", "OIHW"], "nn.max_pool2d": ["NCHW"]})
          }
        }
      }
    }
    return post;
  }

 private:
  AnnotatedRegionSet regions_;
  std::unordered_set<int> to_defuse_mrvl_regions_;
};

Expr MrvlRegions(const Expr& expr, bool only_model_input_downstream_mrvl_region) {
  // Create regions using the annotations.
  AnnotatedRegionSet regions =
      AnnotatedRegionSet::Create(expr, MrvlCompilerBeginOp(), MrvlCompilerEndOp());
  if (mrvl_display_log2) {
    size_t idx = 0;
    for (auto region : regions) {
      // region nodes only record compiler-begin, compiler-end, top-level fn calls or
      //   non-mrvl-fused call-node ops
      // - let's filter out all except non-mrvl-fused call-node ops
      MRVLOG(INFO) << "before merger " << region->GetTarget() << " region[" << idx << "] id "
                   << region->GetID() << " nodes.size() " << region->GetNodes().size();
      for (auto expr : region->GetNodes()) {
        size_t expr_node_idx = 0;
        const auto* call_node = expr.as<CallNode>();
        assert(expr->IsInstance<CallNode>());
        if (!call_node->op->IsInstance<OpNode>()) MRVLOG(INFO) << " * fn: " << call_node->op;
        MRVLOG(INFO) << " op-nodes[" << expr_node_idx++ << "] "
                     << astext_line_dump(AsText(expr, false));
      }
      idx++;
    }
  }

  // Analyze the graph to explore the opportunities of merging regions.
  bool debug = false;
  RegionMerger merger(regions, debug);
  merger.VisitExpr(expr);

  std::unordered_set<int> to_defuse_mrvl_regions;
  // collect to be defused mrvl regions, if needed
  if (only_model_input_downstream_mrvl_region) {
    size_t idx = 0;
    for (auto region : regions) {
      if (region->GetTarget() == "mrvl") {
        bool add_to_defuse_mrvl_regions = true;
        for (auto item : region->GetInputs()) {
          auto begin = Downcast<Call>(item);
          ICHECK(begin->op == MrvlCompilerBeginOp())
              << "Mrvl-Compiler-Error::CompilerBeginOp check failed";
          auto first_arg = begin->args[0];
          // for now, let's assume that a model placeholder arg is represented by
          //   a VarNode or a GlobalVarNode
          bool arg_is_a_placeholder =
              first_arg->IsInstance<GlobalVarNode>() || first_arg->IsInstance<VarNode>();
          if (arg_is_a_placeholder) {
            add_to_defuse_mrvl_regions = false;
            break;
          }
        }
        if (add_to_defuse_mrvl_regions) {
          to_defuse_mrvl_regions.insert(region->GetID());
          if (mrvl_display_log2) {
            MRVLOG(INFO) << "found " << region->GetTarget() << " region[" << idx++ << "] with "
                         << region->GetInputs().size() << " inputs and "
                         << region->GetNodes().size() << " nodes - to be defused";
            for (auto expr : region->GetNodes()) {
              size_t expr_node_idx = 0;
              const auto* call_node = expr.as<CallNode>();
              assert(expr->IsInstance<CallNode>());
              if (!call_node->op->IsInstance<OpNode>()) MRVLOG(INFO) << " * fn: " << call_node->op;
              MRVLOG(INFO) << " op-nodes[" << expr_node_idx++ << "] "
                           << astext_line_dump(AsText(expr, false));
            }
          }
        } else if (mrvl_display_log2) {
          MRVLOG(INFO) << "found " << region->GetTarget() << " region[" << idx++ << "] with "
                       << region->GetInputs().size() << " placeholders & inputs and "
                       << region->GetNodes().size() << " nodes - a model input downstream region";
        }
      } else if (mrvl_display_log2) {
        MRVLOG(INFO) << "found " << region->GetTarget() << " region[" << idx++ << "] with "
                     << region->GetInputs().size() << " inputs and " << region->GetNodes().size()
                     << " nodes";
      }
    }
  }

  // - Remove annotations that are not in the region boundaries
  debug = true;
  MrvlMergeAnnotations merge_anno(regions, debug);
  MRVLOG(INFO) << "start MrvlPostOrderRewrite()";
  Expr merge_anno_expr = MrvlPostOrderRewrite(expr, &merge_anno, debug);

  // - Defuse Mrvl regions and convert layout back to before fusing for fused-conv2d and
  //   fused-maxpool2d ops
  MrvlDefuseRegions defuse(merge_anno.GetRegions(), to_defuse_mrvl_regions, debug);
  // Expr new_expr = MrvlPostOrderRewrite(merge_anno_expr, &defuse, debug);
  MrvlConvertLayoutRegions convert_layout(merge_anno.GetRegions(), to_defuse_mrvl_regions, debug);
  // Expr new_expr = MrvlPostOrderRewrite(merge_anno_expr, &convert_layout, debug);
  return merge_anno_expr;
}

}  // namespace mrvl_regions

namespace transform {

Pass MrvlRegions(bool only_model_input_downstream_mrvl_region) {
  runtime::TypedPackedFunc<Function(Function, IRModule, PassContext)> part_func =
      [=](Function f, IRModule m, PassContext pc) {
        return Downcast<Function>(
            mrvl_regions::MrvlRegions(f, only_model_input_downstream_mrvl_region));
      };
  auto merged = CreateFunctionPass(part_func, 0, "MrvlRegions", {});
  return Sequential({merged, InferType()});
}

TVM_REGISTER_GLOBAL("relay._transform.MrvlRegions")
    .set_body_typed([](bool only_model_input_downstream_mrvl_region) {
      return transform::MrvlRegions(only_model_input_downstream_mrvl_region);
    });

}  // namespace transform
}  // namespace relay
}  // namespace tvm
