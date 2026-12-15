// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/cpu_opset/common/pass/disable_bf16_comp_lstm_sequence.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "transformations/transformation_pipeline.h"
#include "openvino/op/constant.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/lstm_sequence.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/transpose.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace {

const std::string name_data = "data";
const std::string name_shape_of = "shape_of";
const std::string name_sequence_lengths = "sequence_lengths";
const std::string name_lstm = "lstm";
const std::string name_transpose = "transpose";
const std::string name_reshape = "reshape";

struct LSTMShapePattern {
    std::shared_ptr<ov::Model> model;
    std::unordered_set<std::string> matched_nodes;
};

LSTMShapePattern create_model(
    bool sequence_lengths_from_data,
    ov::op::RecurrentSequenceDirection direction = ov::op::RecurrentSequenceDirection::BIDIRECTIONAL) {
    const int64_t num_directions =
        direction == ov::op::RecurrentSequenceDirection::BIDIRECTIONAL ? 2 : 1;
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32,
                                                         ov::PartialShape{1, 4, -1});
    auto input_order = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {0, 2, 1});
    auto data = std::make_shared<ov::op::v1::Transpose>(input, input_order);
    data->set_friendly_name(name_data);

    std::shared_ptr<ov::Node> sequence_lengths;
    if (sequence_lengths_from_data) {
        auto shape_of = std::make_shared<ov::op::v3::ShapeOf>(data, ov::element::i32);
        shape_of->set_friendly_name(name_shape_of);
        auto index = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1}, {1});
        auto axis = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {0});
        sequence_lengths = std::make_shared<ov::op::v8::Gather>(shape_of, index, axis);
        sequence_lengths->set_friendly_name(name_sequence_lengths);
    } else {
        sequence_lengths =
            std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1});
    }

    auto initial_hidden =
        std::make_shared<ov::op::v0::Parameter>(ov::element::f32,
                                                ov::PartialShape{1, num_directions, 2});
    auto initial_cell =
        std::make_shared<ov::op::v0::Parameter>(ov::element::f32,
                                                ov::PartialShape{1, num_directions, 2});
    auto weights =
        std::make_shared<ov::op::v0::Parameter>(ov::element::f32,
                                                ov::PartialShape{num_directions, 8, 4});
    auto recurrence_weights =
        std::make_shared<ov::op::v0::Parameter>(ov::element::f32,
                                                ov::PartialShape{num_directions, 8, 2});
    auto bias =
        std::make_shared<ov::op::v0::Parameter>(ov::element::f32,
                                                ov::PartialShape{num_directions, 8});

    auto lstm = std::make_shared<ov::op::v5::LSTMSequence>(
        data,
        initial_hidden,
        initial_cell,
        sequence_lengths,
        weights,
        recurrence_weights,
        bias,
        2,
        direction);
    lstm->set_friendly_name(name_lstm);

    auto transpose_order = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{4}, {0, 2, 1, 3});
    auto transpose = std::make_shared<ov::op::v1::Transpose>(lstm->output(0), transpose_order);
    transpose->set_friendly_name(name_transpose);

    auto reshape_shape = ov::op::v0::Constant::create(
        ov::element::i32,
        ov::Shape{3},
        std::vector<int32_t>{1, -1, static_cast<int32_t>(num_directions * 2)});
    auto reshape = std::make_shared<ov::op::v1::Reshape>(transpose, reshape_shape, false);
    reshape->set_friendly_name(name_reshape);

    ov::ParameterVector params{input, initial_hidden, initial_cell, weights, recurrence_weights, bias};
    if (!sequence_lengths_from_data) {
        params.push_back(std::static_pointer_cast<ov::op::v0::Parameter>(sequence_lengths));
    }
    const std::unordered_set<std::string> matched_nodes =
        sequence_lengths_from_data
            ? std::unordered_set<std::string>{name_data, name_transpose, name_reshape}
            : std::unordered_set<std::string>{};
    return {std::make_shared<ov::Model>(ov::OutputVector{reshape}, params), matched_nodes};
}

class DisableBF16CompLSTMSequenceTest : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::intel_cpu::DisableBF16CompLSTMSequence>();
    }

    void TearDown() override {
        TransformationTestsF::TearDown();
        if (HasFatalFailure()) {
            return;
        }
        for (const auto& op : model->get_ops()) {
            EXPECT_EQ(ov::is_conversion_disabled(op, ov::element::f32, ov::element::bf16),
                      expected_marked.count(op->get_friendly_name()) > 0)
                << "Unexpected BF16 conversion mark on node: " << op->get_friendly_name();
        }
    }

    std::unordered_set<std::string> expected_marked;
};

}  // namespace

TEST_F(DisableBF16CompLSTMSequenceTest, DynamicSequenceLengthFromLstmInput) {
    auto pattern = create_model(true);
    auto reference = create_model(true);
    model = pattern.model;
    model_ref = reference.model;
    expected_marked = pattern.matched_nodes;
    for (const auto& op : model_ref->get_ops()) {
        if (expected_marked.count(op->get_friendly_name()) > 0) {
            ov::disable_conversion(op, ov::element::f32, ov::element::bf16);
        }
    }
}

TEST_F(DisableBF16CompLSTMSequenceTest, IndependentSequenceLengthsNoOp) {
    auto pattern = create_model(false);
    model = pattern.model;
}

TEST_F(DisableBF16CompLSTMSequenceTest, ForwardSequenceNoOp) {
    auto pattern = create_model(true, ov::op::RecurrentSequenceDirection::FORWARD);
    model = pattern.model;
}

TEST(DisableBF16CompLSTMSequencePipelineTest, MarkupSurvivesPreLptAndPostLpt) {
    auto pattern = create_model(true);
    ov::intel_cpu::Config config;
    config.inferencePrecision = ov::element::bf16;
    config.inferencePrecisionSetExplicitly = true;
    ov::intel_cpu::Transformations transformations(pattern.model, config);

    transformations.UpToLpt();
    transformations.PostLpt();

    const std::unordered_set<std::string> expected_marked{name_data, name_transpose, name_reshape};
    for (const auto& op : pattern.model->get_ops()) {
        if (expected_marked.count(op->get_friendly_name()) > 0) {
            EXPECT_TRUE(ov::is_conversion_disabled(op, ov::element::f32, ov::element::bf16))
                << "BF16 conversion mark was lost on node: " << op->get_friendly_name();
        }
    }
}
