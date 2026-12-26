#pragma once

#include "src/misc/string.h"
#include "src/misc/vector.h"

#include "src/data/row.h"
#include "src/misc/rnd.h"

namespace Data {

class Data : public TVec<TRow> {
private:
    TVec<TRowIdx> rowIdx;

public:
    using TVec<TRow>::TVec;
    using TVec<TRow>::operator[];

public:
    void shuffleIdx( TRnd& rnd );
    std::size_t getInpSize() const;
    std::size_t getBatchesNumber(const std::size_t batchSize) const;
    std::size_t getBatch(
        const std::size_t batchNo,
        const std::size_t batchSize,
        TVec<float>& input,
        TVec<float>& target
    ) const;




};

using CData = const Data;

void loadFromCsv(
    Data& trainData,
    Data& validData,
    Data& testData,
    const double pTrain,
    const double pValid,
    const double pTest,

    CString& filePath,
    const std::size_t rndSeed,
    const std::size_t lastDup,           //max duplicates
    const std::size_t skipHeader,
    const double pSkip,
    const char separator
);

}
