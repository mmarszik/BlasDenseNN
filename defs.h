#pragma once

#include <cstdlib>

namespace BDNN {

using TFloat = float;
using CFloat = const TFloat;

using TSize  = std::size_t;
using CSize  = const TSize;


constexpr static TSize MEM_ALIGNMENT = 64;
constexpr static TFloat NEGATIVE_SLOP = 0.1;


enum class ACT_F {
    RELU,
    LRELU,
    LIN
};



}
