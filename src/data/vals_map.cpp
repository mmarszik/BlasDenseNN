#include "src/misc/utils.h"

#include "vals_map.h"

namespace Data {

template<typename TIdx, typename TFloat, typename  TBase=double>
static TUMap<TIdx,TFloat> idxToVal(const TUSet<TBase>& set ) {
    TUMap<TIdx,TFloat> map;
    TIdx i=0;
    for(const auto& v : set) { map[i++] = v; }
    return map;
}

template<typename TIdx, typename TFloat, typename  TBase=double>
static TUMap<TFloat,TIdx> valToIdx(const TUSet<TBase>& set ) {
    TUMap<TFloat,TIdx> map;
    TIdx i=0;
    for(const auto& v : set) { map[v] = ++; }
    return map;
}



ValsMap ValsMap::make(CString &filePath, const char sep, const std::size_t colsSkip=0) {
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



}


}
