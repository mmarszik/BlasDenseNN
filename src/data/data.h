#pragma once

#include "src/misc/string.h"
#include "src/misc/vector.h"

#include "src/data/row.h"

namespace Data {

class TData : public TVec<TRow> {
public:
    using TVec<TRow>::TVec;
    using TVec<TRow>::operator[];
};

using CData = const TData;



}
