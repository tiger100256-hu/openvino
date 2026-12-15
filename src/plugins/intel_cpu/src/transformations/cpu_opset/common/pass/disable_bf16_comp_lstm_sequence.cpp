// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "disable_bf16_comp_lstm_sequence.hpp"

#include <memory>
#include <vector>

#include "openvino/cc/pass/itt.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/lstm_sequence.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/util/gather_base.hpp"
#include "openvino/op/util/shape_of_base.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/util/pp.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace ov::intel_cpu {

DisableBF16CompLSTMSequence::DisableBF16CompLSTMSequence() {
    MATCHER_SCOPE(DisableBF16CompLSTMSequence);
    using namespace ov::pass::pattern;

    auto data_m = any_input(type_matches(ov::element::f32));
    auto shape_of_m = wrap_type<ov::op::util::ShapeOfBase>({data_m});
    auto sequence_lengths_m = wrap_type<ov::op::util::GatherBase>({shape_of_m, any_input(), any_input()});
    auto lstm_m = wrap_type<ov::op::v5::LSTMSequence>(
        {data_m, any_input(), any_input(), sequence_lengths_m, any_input(), any_input(), any_input()},
        {{"direction", "bidirectional"}});
    auto transpose_m = wrap_type<ov::op::v1::Transpose>({lstm_m, any_input()});
    auto reshape_m = wrap_type<ov::op::v1::Reshape>({transpose_m, any_input()});

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        const auto reshape = pattern_map.at(reshape_m).get_node_shared_ptr();
        if (transformation_callback(reshape)) {
            return false;
        }

        const std::vector<std::shared_ptr<ov::Node>> to_mark{
            pattern_map.at(data_m).get_node_shared_ptr(),
            pattern_map.at(transpose_m).get_node_shared_ptr(),
            reshape,
        };
        for (const auto& node : to_mark) {
            ov::disable_conversion(node, ov::element::f32, ov::element::bf16);
        }
        return true;
    };

    auto matcher = std::make_shared<Matcher>(reshape_m, matcher_name);
    this->register_matcher(matcher, callback);
}

}  // namespace ov::intel_cpu
