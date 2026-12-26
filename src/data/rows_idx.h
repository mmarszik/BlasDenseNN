#pragma once

#include "src/misc/vector.h"
#include "src/misc/string.h"
#include "src/data/defs.h"

namespace Data {



TVecRIdx getRowsIdx(
    CString& filePath,
    const std::size_t maxDup,           //max duplicates
    const std::size_t rndSeed,
    const double pSkip,          //skip probability
    const std::size_t skipHeader,
    const std::size_t notCompareCols,   //one (target) or two (target and weight) columns not used to comparing
    const char sep = ','
);

}
