// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

namespace ov::intel_cpu {

/**
 * @brief Keeps a dynamic bidirectional LSTM sequence and its output reshape in fp32
 *        when the CPU plugin infers in BF16.
 *
 *      Data -> ShapeOf -> Gather -> LSTMSequence -> Transpose -> Reshape
 *       |                              ^
 *       +------------------------------+
 *
 * The LSTM sequence_lengths input is derived from the LSTM data through a
 * ShapeOf/Gather chain. EnforceInferencePrecision can otherwise lower the data
 * and post-LSTM reshape path to BF16 while the LSTM sequence itself is a
 * mandatory BF16 node. The resulting precision boundary corrupts the sequence
 * state consumed by later periodic or recurrent computations.
 *
 * The data source, Transpose and Reshape are marked with
 * @ref ov::disable_conversion(node, f32, bf16), preserving the precision-sensitive
 * dynamic sequence-length input and LSTM output layout in fp32 while the recurrent
 * computation remains on its mandatory BF16 path.
 */
class DisableBF16CompLSTMSequence : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("DisableBF16CompLSTMSequence");
    DisableBF16CompLSTMSequence();
};

}  // namespace ov::intel_cpu
