#pragma once

#include "src/misc/vector.h"
#include "src/misc/string.h"
#include "src/data/defs.h"

#include "src/data/row.h"

namespace Data {

class ValsMap {
private:
    const TVec< TUMap<TMappedInp, TDataInp > > inpToVal;
    const TVec< TUMap<TDataInp, TMappedInp > > inpToIdx;
    const TUMap<TMappedOut, TDataOut> outToVal;
    const TUMap<TDataOut, TMappedOut > outToIdx;

    ValsMap(
        const TVec< TUMap<TMappedInp, TDataInp > >& inpToVal,
        const TVec< TUMap<TDataInp, TMappedInp > >& inpToIdx,
        const TUMap<TMappedOut, TDataOut >& outToVal,
        const TUMap<TDataOut, TMappedOut >& outToIdx
    ) : inpToVal(inpToVal)
      , inpToIdx(inpToIdx)
      , outToVal(outToVal)
      , outToIdx(outToIdx)
    {
    }

public:
    static ValsMap make(CString &filePath, const char sep, const std::size_t colsSkip=0);



};


}

