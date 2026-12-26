#include <algorithm>
#include <ranges>
#include <fstream>
#include <unordered_map>
#include <cassert>

#include "src/misc/rnd.h"

#include "rows_idx.h"

namespace Data {

TVecRIdx getRowsIdx(
    CString& filePath,
    const std::size_t maxDup,           //max duplicates
    const std::size_t rndSeed,
    const double pSkip,            //skip probability
    const std::size_t skipHeader,
    const std::size_t notCompareCols, //one (target) or two (target and weight) columns not used to comparing
    const char sep
) {
    std::hash<TString> rowHasher;

    const auto getRowHash = [&rowHasher,&notCompareCols,&sep](TString row) {
        std::size_t i=0;
        while( row.size() > 0 && i<notCompareCols ) {
            i += row.back() == sep;
            row.pop_back();
        }
        return rowHasher(row);
    };

    using T_HASH = std::size_t;
    using T_MAP  = std::unordered_map< T_HASH, TVecRIdx >;

    //returns map of row index by the same hash of input.
    const auto getMap = [&]  {
        std::uniform_real_distribution<double> d( 0.0 , 1.0 );
        TRnd rnd( rndSeed );
        T_MAP map;
        std::ifstream inpStream( filePath );
        if( ! inpStream.is_open() ) {
            throw std::runtime_error("cant open input file");
        }
        TString line;
        for( TRowIdx rowNum=0 ; std::getline(inpStream,line) ; rowNum++ ) {
            if( rowNum < skipHeader || d(rnd) < pSkip ) {
                continue;
            }
            const T_HASH h = getRowHash(line);
            if( map.count(h) == 0 ) {
                map[h] = TVecRIdx();
            }
            TVecRIdx& v = map.at(h);
            v.insert( v.begin() , rowNum );
            if( v.size() > maxDup ) {
                v.pop_back();
            }
        }
        return map;
    };


    TVecRIdx rowsIdx;
    for( const TVecRIdx& v : getMap() | std::views::values ) {
        for( const TRowIdx i : v ) {
            rowsIdx.emplace_back( i );
        }
        //v.clear();
        //v.shrink_to_fit();
    }

    std::sort( rowsIdx.begin(), rowsIdx.end() );
    return rowsIdx;
}


}
