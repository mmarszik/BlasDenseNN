#pragma once

#include "src/misc/vector.h"
#include "src/misc/string.h"
#include "src/data/defs.h"

#include "src/data/row.h"

namespace Data {

class ValsMap {
private:
    const TVec< TUMap<TMappedInp, TFloat > > _inpToVal;
    const TVec< TUMap<TFloat, TMappedInp > > _inpToIdx;
    const TUMap<TMappedOut, TFloat > _outToVal;
    const TUMap<TFloat, TMappedOut > _outToIdx;

    ValsMap(
        const TVec< TUMap<TMappedInp, TFloat > >& _inpToVal,
        const TVec< TUMap<TFloat, TMappedInp > >& _inpToIdx,
        const TUMap<TMappedOut, TFloat >& _outToVal,
        const TUMap<TFloat, TMappedOut >& _outToIdx
    ) : _inpToVal(_inpToVal)
      , _inpToIdx(_inpToIdx)
      , _outToVal(_outToVal)
      , _outToIdx(_outToIdx)
    {
    }

public:
    static ValsMap make(CString &filePath, const char sep, const std::size_t colsSkip=0);



};


}

