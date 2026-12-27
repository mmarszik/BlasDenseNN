#include <iostream>
#include <fstream>
#include <cassert>
#include <algorithm>
#include "data.h"
#include "rows_idx.h"
#include "src/misc/utils.h"
#include "src/misc/rnd.h"

namespace Data {

void Data::shuffleIdx( TRnd& rnd ) {
    if( rowIdx.size() != size()  ) {
        rowIdx.resize( size() );
        for( TRowIdx i=0 ; i<size() ; i++ ) {
            rowIdx[i] = i;
        }
    }
    std::shuffle( rowIdx.begin() , rowIdx.end() , rnd );
}

std::size_t Data::getInpSize() const {
    return cbegin()->inp.size();
}

std::size_t Data::getBatchesNumber(const std::size_t batchSize) const {
    return size() / batchSize + ( size() % batchSize > 0 );
}

std::size_t Data::getBatch(const std::size_t batchNo, const std::size_t batchSize, TVec<float> &input, TVec<float> &target) const {
    const std::size_t start = batchNo * batchSize;
    const std::size_t end   = std::min( start + batchSize , size() );
    input.clear();
    target.clear();
    for( std::size_t i=start ; i<end ; i++ ) {
        const TRow& row = at(rowIdx[i]);
        for( auto v : row.inp ) {
            input.emplace_back( static_cast<float>(v) );
        }
        target.emplace_back( row.out ); //TODO: many targets
    }
    return end - start;
}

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
) {
    if( pTrain < 0 || pValid < 0 || pTest < 0 ) {
        throw std::runtime_error("Invalid pTrain < 0 || pValid < 0 || pTest < 0" );
    }
    if( std::abs( pTrain + pValid + pTest - 1.0 ) > 1E-9 ) {
        throw std::runtime_error("std::abs( pTrain + pValid + pTest - 1.0 ) == " + std::to_string(std::abs( pTrain + pValid + pTest - 1.0 ) ));
    }

    CVecRIdx rowsIdx = getRowsIdx(filePath,lastDup,rndSeed+4321,pSkip,skipHeader,1,separator);

    trainData.clear();
    validData.clear();
    testData.clear();

    if( rowsIdx.size() < 1 ) {
        throw std::runtime_error("Not found records: " + filePath);
    }

    std::ifstream file(filePath);
    if( !file.is_open() ) {
        throw std::runtime_error("Cant open file: " + filePath);
    }

    TRnd rnd( rndSeed+1234 );
    std::uniform_real_distribution<double> d( 0.0 , 1.0 );

    std::size_t colsNum=0;
    const std::size_t outSize = 1;
    TString line;
    std::size_t skipped = 0;
    for( TRowIdx fileRowIdx=0,dataRowIdx=0 ; std::getline(file, line) ; fileRowIdx++ ) {
        if( rowsIdx[dataRowIdx] != fileRowIdx ) {
            skipped ++ ;
            continue;
        }
        CVec<double> tmpVec = strToVector<double>(line,separator);
        TRow row;
        row.inp.resize( tmpVec.size()-outSize-WEIGHT_SIZE );
        std::size_t i=0;
        while( i<tmpVec.size()-outSize-WEIGHT_SIZE ) {
            if( tmpVec[i] > std::numeric_limits<TDataInp>::max() ) { throw std::runtime_error( "Invalid input value at row: " + std::to_string(fileRowIdx) ); }
            if( tmpVec[i] < std::numeric_limits<TDataInp>::lowest() ) { throw std::runtime_error( "Invalid input value at row: " + std::to_string(fileRowIdx) ); }
            row.inp[i] = static_cast<TDataInp>(tmpVec[i]);
            i++;
        }
        if( tmpVec[i] > std::numeric_limits<TDataOut>::max() ) { throw std::runtime_error( "Invalid output value at row: " + std::to_string(fileRowIdx) ); }
        if( tmpVec[i] < std::numeric_limits<TDataOut>::lowest() ) { throw std::runtime_error( "Invalid output value at row: " + std::to_string(fileRowIdx) ); }
        row.out = static_cast<TDataOut>(tmpVec[i]);
#ifdef IS_WEIGHT
        row.weight = weights[ static_cast<TWeight>(v[++i]) ];
#endif

        if( colsNum != 0 && colsNum != tmpVec.size() ) {
            throw std::runtime_error("Invalid columns number at row::" + std::to_string(fileRowIdx) );
        }
        colsNum = tmpVec.size();

        const double r = d(rnd);
        if( r < pTrain ) {
            trainData.emplace_back( std::move(row) );
        } else if( r < pTrain + pValid ) {
            validData.emplace_back( std::move(row) );
        } else {
            testData.emplace_back( std::move(row) );
        }

        dataRowIdx++;
    }

    std::cout << "------------------------" << std::endl;
    std::cout << "read rows number:" << rowsIdx.size() << std::endl;
    std::cout << "skipped:" << skipped << std::endl;
    std::cout << "training size:" << trainData.size() << std::endl;
    std::cout << "validation size:" << validData.size() << std::endl;
    std::cout << "test size:" << testData.size() << std::endl;
    std::cout << "------------------------" << std::endl;

}
}
