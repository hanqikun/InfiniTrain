#include <algorithm>
#include <cmath>
#include <memory>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/activations.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/device.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
namespace {

std::shared_ptr<Tensor> MakeArange(const std::vector<int64_t> &dims,
                                   const Device &device) {
  std::vector<float> data(std::accumulate(dims.begin(), dims.end(), 1LL,
                                          std::multiplies<int64_t>()));
  std::iota(data.begin(), data.end(), 0.0f);
  return std::make_shared<Tensor>(data.data(), dims, DataType::kFLOAT32,
                                  device);
}

std::vector<float> Flatten(const std::shared_ptr<Tensor> &tensor) {
  auto host = test::ToFlatHostTensor(tensor);
  const auto *ptr = static_cast<const float *>(host->DataPtr());
  return std::vector<float>(ptr, ptr + host->NumElements());
}

// ---------------------------------------------------------------------------
// Feedback：记录算子对输入布局的支持情况，并提供回退计数与原因
// ---------------------------------------------------------------------------
TEST(StrideFeedbackTest, RecordsNativeAndFallbackPerOp) {
  auto &feedback = feedback::StrideFeedback::Instance();
  const bool old_enabled = feedback.enabled();
  feedback.SetEnabled(true);
  feedback.Reset();

  auto tensor = MakeArange({3, 4}, Device());
  // Cast 在 CPU/CUDA 两个后端都会走算子入口的布局协商
  auto contiguous_result =
      std::make_shared<Tensor>(tensor->To(DataType::kBFLOAT16));
  auto transposed = tensor->Transpose(0, 1);
  auto view_result =
      std::make_shared<Tensor>(transposed->To(DataType::kBFLOAT16));
  static_cast<void>(contiguous_result);
  static_cast<void>(view_result);

  const auto snapshot = feedback.Snapshot();
  ASSERT_FALSE(snapshot.empty());
  bool found = false;
  for (const auto &record : snapshot) {
    EXPECT_EQ(record.calls, record.native + record.fallback + record.violation);
    if (record.op == "Cast") {
      found = true;
      EXPECT_GE(record.fallback, 1u) << feedback.Report();
    }
  }
  EXPECT_TRUE(found) << feedback.Report();

  const auto report = feedback.Report();
  EXPECT_NE(report.find("[StrideFeedback]"), std::string::npos);

  feedback.Reset();
  EXPECT_TRUE(feedback.Snapshot().empty());
  feedback.SetEnabled(old_enabled);
}

// ---------------------------------------------------------------------------
// 核心算子在非连续输入下与连续输入结果一致
// ---------------------------------------------------------------------------
class StrideCoreOpTest : public test::InfiniTrainTest {};

TEST_P(StrideCoreOpTest, ElementwiseBinaryAcceptsNonContiguousInput) {
  auto device = GetDevice();
  auto base = MakeArange({4, 6}, device);
  auto view = base->Transpose(0, 1);    // [6, 4]，strides=[1, 6]
  auto reference = view->Contiguous();  // 同值、连续
  ASSERT_FALSE(view->IsContiguous());
  ASSERT_TRUE(reference->IsContiguous());

  auto other = MakeArange({6, 4}, device);
  auto from_view = view->Add(other);
  auto from_reference = reference->Add(other);
  EXPECT_EQ(Flatten(from_view), Flatten(from_reference));
}

TEST_P(StrideCoreOpTest, ElementwiseUnaryAcceptsNonContiguousInput) {
  auto device = GetDevice();
  auto base = MakeArange({2, 3, 5}, device);
  auto view = base->Slice(2, 1, 4);  // [2, 3, 3]，strides=[15, 5, 1]
  auto reference = view->Contiguous();
  ASSERT_FALSE(view->IsContiguous());

  EXPECT_EQ(Flatten(view->Mul(2.0f)), Flatten(reference->Mul(2.0f)));
  EXPECT_EQ(Flatten(view->Exp()), Flatten(reference->Exp()));
}

TEST_P(StrideCoreOpTest, MatmulAcceptsNonContiguousInput) {
  auto device = GetDevice();
  auto a_base = MakeArange({3, 2, 4}, device);
  auto a_view = a_base->Transpose(0, 1);  // [2, 3, 4]，strides=[4, 12, 1]
  auto a_reference = a_view->Contiguous();
  ASSERT_FALSE(a_view->IsContiguous());

  auto b = MakeArange({2, 4, 5}, device);
  EXPECT_EQ(Flatten(a_view->Matmul(b)), Flatten(a_reference->Matmul(b)));
}

TEST_P(StrideCoreOpTest, MatmulFallsBackWhenLayoutUnmappable) {
  auto device = GetDevice();
  auto &feedback = feedback::StrideFeedback::Instance();
  const bool old_enabled = feedback.enabled();
  feedback.SetEnabled(true);
  feedback.Reset();

  // 最后两维都按 step=2 切片，strides 均不为 1，cuBLAS 的 ld/OP_T 无法零
  // 拷贝映射，应回退为物化连续副本后再计算。
  auto a_base = MakeArange({2, 8, 8}, device);
  auto a_view = a_base->Slice(1, 0, 8, 2)->Slice(2, 0, 8, 2);  // [2, 4, 4]
  ASSERT_FALSE(a_view->IsContiguous());
  auto b = MakeArange({2, 4, 5}, device);
  auto got = a_view->Matmul(b);
  auto expected = a_view->Contiguous()->Matmul(b);
  const auto got_values = Flatten(got);
  const auto expected_values = Flatten(expected);
  ASSERT_EQ(got_values.size(), expected_values.size());
  for (size_t i = 0; i < got_values.size(); ++i) {
    const float tol = std::max(1e-3f, 1e-4f * std::fabs(expected_values[i]));
    EXPECT_NEAR(got_values[i], expected_values[i], tol) << "i=" << i;
  }

  bool found = false;
  for (const auto &record : feedback.Snapshot()) {
    if (record.op == "MatmulForward") {
      found = true;
      EXPECT_GE(record.fallback, 1u) << feedback.Report();
    }
  }
  EXPECT_TRUE(found) << feedback.Report();

  feedback.Reset();
  feedback.SetEnabled(old_enabled);
}

TEST_P(StrideCoreOpTest, MatmulUsesNativeZeroCopyPath) {
  SKIP_CPU();
  auto device = GetDevice();
  auto &feedback = feedback::StrideFeedback::Instance();
  const bool old_enabled = feedback.enabled();
  feedback.SetEnabled(true);
  feedback.Reset();

  // 转置视图：最后两维有一维 stride==1，应走 ld/OP_T 零拷贝路径。
  auto a_base = MakeArange({2, 128, 512}, device);
  auto a_view = a_base->Transpose(1, 2);  // [2, 512, 128]
  ASSERT_FALSE(a_view->IsContiguous());
  auto b = MakeArange({2, 128, 256}, device);
  auto got = a_view->Matmul(b);
  auto expected = a_view->Contiguous()->Matmul(b);
  const auto got_values = Flatten(got);
  const auto expected_values = Flatten(expected);
  ASSERT_EQ(got_values.size(), expected_values.size());
  for (size_t i = 0; i < got_values.size(); ++i) {
    const float tol = std::max(1e-3f, 1e-4f * std::fabs(expected_values[i]));
    EXPECT_NEAR(got_values[i], expected_values[i], tol) << "i=" << i;
  }

  bool found = false;
  for (const auto &record : feedback.Snapshot()) {
    if (record.op == "MatmulForward") {
      found = true;
      EXPECT_GE(record.native, 1u) << feedback.Report();
    }
  }
  EXPECT_TRUE(found) << feedback.Report();

  feedback.Reset();
  feedback.SetEnabled(old_enabled);
}

TEST_P(StrideCoreOpTest, LinearAcceptsNonContiguousInput) {
  auto device = GetDevice();
  // [2, 8, 3] -> transpose(1, 2) -> [2, 3, 8]，非连续
  auto input_base = MakeArange({2, 8, 3}, device);
  auto input_view = input_base->Transpose(1, 2);
  auto input_reference = input_view->Contiguous();
  ASSERT_FALSE(input_view->IsContiguous());

  auto weight = MakeArange({5, 8}, device);
  auto bias = MakeArange({5}, device);

  auto out_view = std::make_shared<autograd::Linear>()->Apply(
      {input_view, weight, bias})[0];
  auto out_reference = std::make_shared<autograd::Linear>()->Apply(
      {input_reference, weight, bias})[0];
  auto lhs = Flatten(out_view);
  auto rhs = Flatten(out_reference);
  ASSERT_EQ(lhs.size(), rhs.size());
  for (size_t i = 0; i < lhs.size(); ++i) {
    EXPECT_NEAR(lhs[i], rhs[i], 1e-4f) << "Mismatch at flat index " << i;
  }
}

TEST_P(StrideCoreOpTest, LinearUsesNativeStridedForwardPath) {
  SKIP_CPU();
  auto device = GetDevice();
  auto input_base = MakeArange({2, 8, 3}, device);
  auto input = input_base->Transpose(1, 2);  // [2, 3, 8]
  auto weight_base = MakeArange({8, 5}, device);
  auto weight = weight_base->Transpose(0, 1);  // [5, 8], transpose=true layout
  auto bias = MakeArange({5}, device);
  ASSERT_FALSE(input->IsContiguous());
  ASSERT_FALSE(weight->IsContiguous());

  auto &feedback = feedback::StrideFeedback::Instance();
  const bool old_enabled = feedback.enabled();
  feedback.SetEnabled(true);
  feedback.Reset();
  auto got =
      std::make_shared<autograd::Linear>()->Apply({input, weight, bias})[0];
  auto expected = std::make_shared<autograd::Linear>()->Apply(
      {input->Contiguous(), weight->Contiguous(), bias})[0];

  const auto got_values = Flatten(got);
  const auto expected_values = Flatten(expected);
  ASSERT_EQ(got_values.size(), expected_values.size());
  for (size_t i = 0; i < got_values.size(); ++i) {
    EXPECT_NEAR(got_values[i], expected_values[i], 2e-4f) << "i=" << i;
  }

  bool found = false;
  for (const auto &record : feedback.Snapshot()) {
    if (record.op == "LinearForward") {
      found = true;
      EXPECT_GT(record.native, 0u) << feedback.Report();
      EXPECT_EQ(record.fallback, 0u) << feedback.Report();
      EXPECT_EQ(record.violation, 0u) << feedback.Report();
    }
  }
  EXPECT_TRUE(found) << feedback.Report();

  feedback.Reset();
  feedback.SetEnabled(old_enabled);
}

TEST_P(StrideCoreOpTest, LinearBackwardUsesNativeStridedPaths) {
  SKIP_CPU();
  auto device = GetDevice();
  auto input_base = MakeArange({2, 8, 3}, device);
  auto input = input_base->Transpose(1, 2);  // [2, 3, 8]
  auto weight_base = MakeArange({8, 5}, device);
  auto weight = weight_base->Transpose(0, 1);  // [5, 8]
  auto grad_base = MakeArange({2, 5, 3}, device);
  auto grad_output = grad_base->Transpose(1, 2);  // [2, 3, 5]
  ASSERT_FALSE(input->IsContiguous());
  ASSERT_FALSE(weight->IsContiguous());
  ASSERT_FALSE(grad_output->IsContiguous());

  auto input_dims = input->Dims();
  auto input_contig = input->Contiguous();
  auto weight_contig = weight->Contiguous();
  auto grad_contig = grad_output->Contiguous();

  auto &feedback = feedback::StrideFeedback::Instance();
  const bool old_enabled = feedback.enabled();
  feedback.SetEnabled(true);
  feedback.Reset();

  auto grad_input = autograd::linear::BackwardInput(
      weight, grad_output, /*transpose=*/true, 8, 5, input_dims);
  auto grad_weight = autograd::linear::BackwardWeight(input, grad_output,
                                                      /*transpose=*/true, 8, 5);
  auto grad_bias = autograd::linear::BackwardBias(grad_output, 5);

  auto ref_grad_input = autograd::linear::BackwardInput(
      weight_contig, grad_contig, /*transpose=*/true, 8, 5, input_dims);
  auto ref_grad_weight = autograd::linear::BackwardWeight(
      input_contig, grad_contig, /*transpose=*/true, 8, 5);
  auto ref_grad_bias = autograd::linear::BackwardBias(grad_contig, 5);

  auto expect_near = [](const std::shared_ptr<Tensor> &got,
                        const std::shared_ptr<Tensor> &expected) {
    const auto got_values = Flatten(got);
    const auto expected_values = Flatten(expected);
    ASSERT_EQ(got_values.size(), expected_values.size());
    for (size_t i = 0; i < got_values.size(); ++i) {
      EXPECT_NEAR(got_values[i], expected_values[i], 2e-4f) << "i=" << i;
    }
  };
  expect_near(grad_input, ref_grad_input);
  expect_near(grad_weight, ref_grad_weight);
  expect_near(grad_bias, ref_grad_bias);

  for (const auto *op :
       {"LinearBackwardInput", "LinearBackwardWeight", "LinearBackwardBias"}) {
    bool found = false;
    for (const auto &record : feedback.Snapshot()) {
      if (record.op == op) {
        found = true;
        EXPECT_GT(record.native, 0u) << feedback.Report();
        EXPECT_EQ(record.fallback, 0u) << feedback.Report();
        EXPECT_EQ(record.violation, 0u) << feedback.Report();
      }
    }
    EXPECT_TRUE(found) << "missing feedback for " << op << "\n"
                       << feedback.Report();
  }

  feedback.Reset();
  feedback.SetEnabled(old_enabled);
}

TEST_P(StrideCoreOpTest, CastAcceptsNonContiguousInput) {
  auto device = GetDevice();
  auto base = MakeArange({3, 4}, device);
  auto view = base->Transpose(0, 1);
  auto reference = view->Contiguous();
  ASSERT_FALSE(view->IsContiguous());

  auto bf16_view = std::make_shared<Tensor>(view->To(DataType::kBFLOAT16));
  auto cast_view = std::make_shared<Tensor>(bf16_view->To(DataType::kFLOAT32));
  auto bf16_reference =
      std::make_shared<Tensor>(reference->To(DataType::kBFLOAT16));
  auto cast_reference =
      std::make_shared<Tensor>(bf16_reference->To(DataType::kFLOAT32));
  EXPECT_EQ(Flatten(cast_view), Flatten(cast_reference));
}

TEST_P(StrideCoreOpTest, FillWritesThroughStrides) {
  auto device = GetDevice();
  auto base = MakeArange({4, 4}, device);
  auto view = base->Slice(1, 1, 3);  // [4, 2]，strides=[4, 1]
  ASSERT_FALSE(view->IsContiguous());

  view->Fill(7.0f);
  auto host = test::ToFlatHostTensor(base);
  const auto *ptr = static_cast<const float *>(host->DataPtr());
  for (int row = 0; row < 4; ++row) {
    EXPECT_FLOAT_EQ(ptr[row * 4 + 0], static_cast<float>(row * 4 + 0));
    EXPECT_FLOAT_EQ(ptr[row * 4 + 1], 7.0f);
    EXPECT_FLOAT_EQ(ptr[row * 4 + 2], 7.0f);
    EXPECT_FLOAT_EQ(ptr[row * 4 + 3], static_cast<float>(row * 4 + 3));
  }
}

TEST_P(StrideCoreOpTest, TransferBetweenDevicesPreservesViewValues) {
  auto device = GetDevice();
  auto base = MakeArange({4, 4}, device);
  auto view = base->Slice(1, 1, 3);  // [4, 2]，strides=[4, 1]
  ASSERT_FALSE(view->IsContiguous());

  auto host_view = std::make_shared<Tensor>(view->To(Device()));
  EXPECT_EQ(Flatten(host_view), Flatten(view));
}

// ---------------------------------------------------------------------------
// Llama3 注意力路径上的算子：非连续视图输入与连续副本结果必须一致
// ---------------------------------------------------------------------------
TEST_P(StrideCoreOpTest, RepeatInterleaveAcceptsNonContiguousInput) {
  auto device = GetDevice();
  auto base = MakeArange({2, 3, 4}, device);
  auto view = base->Transpose(0, 1);  // [3, 2, 4]，strides 非连续
  ASSERT_FALSE(view->IsContiguous());
  auto reference = view->Contiguous();

  // RepeatKVHeads 的实现即为 View + RepeatInterleave + Contiguous
  auto got = view->RepeatInterleave(2, 0);
  auto expected = reference->RepeatInterleave(2, 0);
  EXPECT_EQ(Flatten(got), Flatten(expected));
}

TEST_P(StrideCoreOpTest, BatchedMatmulAcceptsTransposedInput) {
  auto device = GetDevice();
  auto a = MakeArange({2, 3, 5}, device);       // [B, T, K]
  auto b_base = MakeArange({2, 4, 5}, device);  // [B, T2, K]
  auto b = b_base->Transpose(1, 2);             // [B, K, T2]，非连续
  ASSERT_FALSE(b->IsContiguous());

  auto got = a->Matmul(b);
  auto expected = a->Matmul(b->Contiguous());
  EXPECT_EQ(Flatten(got), Flatten(expected));
}

TEST_P(StrideCoreOpTest, LayerNormUsesNativeStridedPath) {
  auto device = GetDevice();
  auto base = MakeArange({2, 4, 5}, device);
  auto input = base->Transpose(1, 2);  // [2, 5, 4], non-contiguous
  ASSERT_FALSE(input->IsContiguous());

  auto weight = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                         DataType::kFLOAT32, device);
  auto bias = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                       DataType::kFLOAT32, device);
  weight->Fill(1.0f);
  bias->Fill(0.0f);

  auto &feedback = feedback::StrideFeedback::Instance();
  const bool old_enabled = feedback.enabled();
  feedback.SetEnabled(true);
  feedback.Reset();
  auto outputs = std::make_shared<autograd::LayerNorm>(1e-5f)->Apply(
      {input, weight, bias});
  static_cast<void>(outputs);

  bool found = false;
  for (const auto &record : feedback.Snapshot()) {
    if (record.op == "LayerNormForward") {
      found = true;
      EXPECT_GT(record.native, 0u) << feedback.Report();
      EXPECT_EQ(record.fallback, 0u) << feedback.Report();
      EXPECT_EQ(record.violation, 0u) << feedback.Report();
    }
  }
  EXPECT_TRUE(found) << feedback.Report();

  feedback.Reset();
  feedback.SetEnabled(old_enabled);
}

TEST_P(StrideCoreOpTest, SoftmaxAcceptsNonContiguousInput) {
  auto device = GetDevice();
  auto base = MakeArange({3, 4}, device);
  auto view = base->Transpose(0, 1);
  ASSERT_FALSE(view->IsContiguous());

  auto got = nn::function::Softmax(view, -1);
  auto expected = nn::function::Softmax(view->Contiguous(), -1);
  const auto got_values = Flatten(got);
  const auto expected_values = Flatten(expected);
  ASSERT_EQ(got_values.size(), expected_values.size());
  for (size_t i = 0; i < got_values.size(); ++i) {
    EXPECT_NEAR(got_values[i], expected_values[i], 1e-6);
  }
}

TEST_P(StrideCoreOpTest, SwiGLUAcceptsNonContiguousInput) {
  auto device = GetDevice();
  auto base = MakeArange({12, 6}, device);
  auto non_contiguous = base->Transpose(0, 1);  // [6, 12]，非连续
  ASSERT_FALSE(non_contiguous->IsContiguous());

  auto got = autograd::SwiGLU().Forward({non_contiguous}).front();
  auto expected =
      autograd::SwiGLU().Forward({non_contiguous->Contiguous()}).front();
  const auto got_values = Flatten(got);
  const auto expected_values = Flatten(expected);
  ASSERT_EQ(got_values.size(), expected_values.size());
  for (size_t i = 0; i < got_values.size(); ++i) {
    EXPECT_NEAR(got_values[i], expected_values[i], 1e-6);
  }
}

TEST_P(StrideCoreOpTest, ExpandBackwardAccumulatesBroadcastGradients) {
  auto device = GetDevice();
  auto input = MakeArange({1, 3}, device);
  input->RequiresGrad();
  auto expanded = input->Expand({2, 4, 3});
  ASSERT_EQ(expanded->Dims(), (std::vector<int64_t>{2, 4, 3}));

  auto grad = MakeArange({2, 4, 3}, device);
  expanded->Backward(grad);
  ASSERT_NE(input->grad(), nullptr);
  EXPECT_EQ(Flatten(input->grad()), (std::vector<float>{84.0f, 92.0f, 100.0f}));
}

TEST_P(StrideCoreOpTest, PermuteBackwardRestoresInputLayout) {
  auto device = GetDevice();
  auto input = MakeArange({2, 3, 4}, device);
  input->RequiresGrad();
  auto output = input->Permute({2, 0, 1});
  ASSERT_EQ(output->Dims(), (std::vector<int64_t>{4, 2, 3}));

  auto grad = MakeArange({4, 2, 3}, device);
  output->Backward(grad);
  ASSERT_NE(input->grad(), nullptr);

  std::vector<float> expected;
  expected.reserve(24);
  for (int64_t b = 0; b < 2; ++b) {
    for (int64_t c = 0; c < 3; ++c) {
      for (int64_t d = 0; d < 4; ++d) {
        expected.push_back(static_cast<float>((d * 2 + b) * 3 + c));
      }
    }
  }
  EXPECT_EQ(Flatten(input->grad()), expected);
}

TEST_P(StrideCoreOpTest, SliceBackwardWritesSelectedRegionOnly) {
  auto device = GetDevice();
  auto input = MakeArange({3, 4}, device);
  input->RequiresGrad();
  auto sliced = input->Slice({1, 1}, {3, 3}, {1, 1});
  ASSERT_EQ(sliced->Dims(), (std::vector<int64_t>{2, 2}));

  std::vector<float> grad_values{1.0f, 2.0f, 3.0f, 4.0f};
  auto grad_tensor =
      std::make_shared<Tensor>(grad_values.data(), std::vector<int64_t>{2, 2},
                               DataType::kFLOAT32, device);
  sliced->Backward(grad_tensor);
  ASSERT_NE(input->grad(), nullptr);
  EXPECT_EQ(Flatten(input->grad()),
            (std::vector<float>{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 2.0f, 0.0f,
                                0.0f, 3.0f, 4.0f, 0.0f}));
}

TEST_P(StrideCoreOpTest, NarrowBackwardWritesSelectedRegionOnly) {
  auto device = GetDevice();
  auto input = MakeArange({3, 4}, device);
  input->RequiresGrad();
  auto narrowed = input->Narrow(0, 1, 2);
  ASSERT_EQ(narrowed->Dims(), (std::vector<int64_t>{2, 4}));

  auto grad = MakeArange({2, 4}, device);
  grad = grad->Add(1.0f);
  narrowed->Backward(grad);
  ASSERT_NE(input->grad(), nullptr);
  EXPECT_EQ(Flatten(input->grad()),
            (std::vector<float>{0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f,
                                5.0f, 6.0f, 7.0f, 8.0f}));
}

// ---------------------------------------------------------------------------
// 跨步广播 Elementwise（RoPE rotate_half 的典型布局）：
// a 为最后一维 step=2 的切片，b 为 [1, 3, 1] 跨步视图；保留原 BroadcastMeta
// 内核结构，只去掉输入物化，前向/反向都不再拷贝。
// ---------------------------------------------------------------------------
TEST_P(StrideCoreOpTest, ElementwiseBroadcastStridedForwardMatchesContiguous) {
  auto device = GetDevice();
  auto a_base = MakeArange({2, 3, 8}, device);
  auto a = a_base->Slice(2, 0, 8, 2);  // [2, 3, 4], strides [24, 8, 2]
  auto b_base = MakeArange({1, 3, 2}, device);
  auto b = b_base->Slice(2, 0, 1, 1);  // [1, 3, 1]
  ASSERT_FALSE(a->IsContiguous());
  ASSERT_FALSE(b->IsContiguous());

  auto got = a->Mul(b);
  auto expected = a->Contiguous()->Mul(b->Contiguous());
  ASSERT_EQ(got->Dims(), expected->Dims());
  EXPECT_EQ(Flatten(got), Flatten(expected));
}

TEST_P(StrideCoreOpTest, ElementwiseBroadcastStridedForwardUsesNativePath) {
  SKIP_CPU();
  auto device = GetDevice();
  auto &feedback = feedback::StrideFeedback::Instance();
  const bool old_enabled = feedback.enabled();
  feedback.SetEnabled(true);
  feedback.Reset();

  auto a_base = MakeArange({2, 3, 8}, device);
  auto a = a_base->Slice(2, 0, 8, 2);  // [2, 3, 4], strides [24, 8, 2]
  auto b_base = MakeArange({1, 3, 2}, device);
  auto b = b_base->Slice(2, 0, 1, 1);  // [1, 3, 1]
  auto got = a->Mul(b);
  static_cast<void>(got);

  bool found = false;
  for (const auto &record : feedback.Snapshot()) {
    if (record.op == "ElementwiseBinaryForward") {
      found = true;
      EXPECT_GT(record.native, 0u) << feedback.Report();
      EXPECT_EQ(record.fallback, 0u) << feedback.Report();
      EXPECT_EQ(record.violation, 0u) << feedback.Report();
    }
  }
  EXPECT_TRUE(found) << feedback.Report();

  feedback.Reset();
  feedback.SetEnabled(old_enabled);
}

TEST_P(StrideCoreOpTest, ElementwiseBroadcastStridedBackwardMatchesContiguous) {
  auto device = GetDevice();
  auto a_base = MakeArange({2, 3, 8}, device);
  auto a = a_base->Slice(2, 0, 8, 2)->RequiresGrad();  // [2, 3, 4]
  auto b_base = MakeArange({1, 3, 2}, device);
  auto b = b_base->Slice(2, 0, 1, 1)->RequiresGrad();  // [1, 3, 1]

  auto output = a->Mul(b);
  auto grad = MakeArange({2, 3, 4}, device)->Add(1.0f);
  output->Backward(grad);
  ASSERT_NE(a->grad(), nullptr);
  ASSERT_NE(b->grad(), nullptr);

  // 对照组：先物化连续副本，再走原来的连续广播反向。
  auto a_ref = a_base->Slice(2, 0, 8, 2)->Contiguous()->RequiresGrad();
  auto b_ref = b_base->Slice(2, 0, 1, 1)->Contiguous()->RequiresGrad();
  auto output_ref = a_ref->Mul(b_ref);
  output_ref->Backward(grad->Contiguous());
  ASSERT_NE(a_ref->grad(), nullptr);
  ASSERT_NE(b_ref->grad(), nullptr);

  const auto grad_a = Flatten(a->grad());
  const auto grad_a_ref = Flatten(a_ref->grad());
  ASSERT_EQ(grad_a.size(), grad_a_ref.size());
  for (size_t i = 0; i < grad_a.size(); ++i) {
    EXPECT_NEAR(grad_a[i], grad_a_ref[i], 1e-4f) << "grad_a i=" << i;
  }
  const auto grad_b = Flatten(b->grad());
  const auto grad_b_ref = Flatten(b_ref->grad());
  ASSERT_EQ(grad_b.size(), grad_b_ref.size());
  for (size_t i = 0; i < grad_b.size(); ++i) {
    EXPECT_NEAR(grad_b[i], grad_b_ref[i], 1e-4f) << "grad_b i=" << i;
  }
}

TEST_P(StrideCoreOpTest, ElementwiseBroadcastStridedBackwardUsesNativePath) {
  SKIP_CPU();
  auto device = GetDevice();
  auto &feedback = feedback::StrideFeedback::Instance();
  const bool old_enabled = feedback.enabled();
  feedback.SetEnabled(true);
  feedback.Reset();

  auto a_base = MakeArange({2, 3, 8}, device);
  auto a = a_base->Slice(2, 0, 8, 2)->RequiresGrad();  // [2, 3, 4]
  auto b_base = MakeArange({1, 3, 2}, device);
  auto b = b_base->Slice(2, 0, 1, 1)->RequiresGrad();  // [1, 3, 1]
  auto output = a->Mul(b);
  auto grad = MakeArange({2, 3, 4}, device)->Add(1.0f);
  output->Backward(grad);

  bool found = false;
  for (const auto &record : feedback.Snapshot()) {
    if (record.op == "ElementwiseBinaryBackward") {
      found = true;
      EXPECT_GT(record.native, 0u) << feedback.Report();
      EXPECT_EQ(record.fallback, 0u) << feedback.Report();
      EXPECT_EQ(record.violation, 0u) << feedback.Report();
    }
  }
  EXPECT_TRUE(found) << feedback.Report();

  feedback.Reset();
  feedback.SetEnabled(old_enabled);
}

INFINI_TRAIN_REGISTER_TEST(StrideCoreOpTest);

}  // namespace
}  // namespace infini_train
