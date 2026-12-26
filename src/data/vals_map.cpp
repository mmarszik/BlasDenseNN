#include <fstream>
#include "src/misc/utils.h"

#include "vals_map.h"

namespace Data {

template<typename TIdx, typename TFloat, typename  TBase>
static TUMap<TIdx,TFloat> getIdxToVal(const TUSet<TBase>& set ) {
    TUMap<TIdx,TFloat> map;
    TIdx i=0;
    for(const auto& v : set) { map[i++] = v; }
    return map;
}

template<typename TIdx, typename TFloat, typename  TBase>
static TUMap<TFloat,TIdx> getValToIdx(const TUSet<TBase>& set ) {
    TUMap<TFloat,TIdx> map;
    TIdx i=0;
    for(const auto& v : set) { map[v] = i++; }
    return map;
}

ValsMap ValsMap::make(CString &filePath, const char sep, const std::size_t colsSkip) {
    using TBase = float;
    TVec<TUSet<TBase>> sets;

    std::ifstream file(filePath);
    if( !file.is_open() ) {
        throw std::runtime_error("Cant open file: " + filePath);
    }

    TString line;
    for( TRowIdx fileRowIdx=0 ; std::getline(file, line) ; fileRowIdx++ ) {
        const TVec<TBase> v = strToVector<TBase>(line,sep);
        if( sets.size() == 0 ) {
            sets.resize( v.size() - colsSkip );
        } else {
            if( sets.size() != v.size()-colsSkip ) {
                throw std::runtime_error("Invalid row size at: " + filePath + "; " + std::to_string(fileRowIdx) );
            }
        }
        for( std::size_t i=0 ; i<v.size()-colsSkip ; i++ ) {
            sets[i].insert( v[i] );
        }

    }


    TVec< TUMap<TMappedInp, TFloat > > inpToVal;
    TVec< TUMap<TFloat, TMappedInp > > inpToIdx;

    for( std::size_t i=0 ; i+1<sets.size() ; i++ ) {
        inpToVal.emplace_back( getIdxToVal<TMappedInp,TFloat,TBase>(sets[i]) );
        inpToIdx.emplace_back( getValToIdx<TMappedInp,TFloat,TBase>(sets[i]) );
    }
    return ValsMap(
        inpToVal,
        inpToIdx,
        getIdxToVal<TMappedOut,TFloat,TBase>(sets.back()),
        getValToIdx<TMappedOut,TFloat,TBase>(sets.back())
    );
}


}
