#pragma once

#include "src/data/defs.h"

namespace Data {

struct TRow {
    TInpVec    inp;   //input
    TMappedOut out;   //target
#ifdef IS_WEIGHT
    TWeight weight; //weight
#endif

};

using CRow = const TRow;

}
