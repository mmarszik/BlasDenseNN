#pragma once

#include <cinttypes>
#include <unordered_map>
#include <unordered_set>

#include "src/misc/vector.h"

namespace Data {

//#ifdef IS_WEIGHT

#ifdef IS_WEIGHT
#define WEIGHT_M( __W__ ) __W__
#define WEIGHT_SIZE 1
#else
#define WEIGHT_M( __W__ ) 1
#define WEIGHT_SIZE 0
#endif


using TDataInp = short;
using TDataOut = float;

//TODO: indexes of values
// using TMappedInp  = std::uint8_t;
// using TMappedOut  = std::uint16_t;

using TMappedInp  = std::int16_t;
using TMappedOut  = std::int32_t;

using TWeight   = float;
using CWeight   = const TWeight;

using TRowIdx = std::uint32_t;
using CRowIdx = const TRowIdx;

using TVecRIdx = TVec<TRowIdx>;
using CVecRIdx = const TVecRIdx;

using TInpVec = TVec<TMappedInp>;

template<typename T1,typename T2>
using TUMap = std::unordered_map<T1,T2>;

template<typename T>
using TUSet = std::unordered_set<T>;


}
