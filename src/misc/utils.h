#pragma once

#include <sstream>
#include "src/misc/string.h"
#include "src/misc/vector.h"

TString trim(TString s);
TString lower(TString s);

template<typename T>
static TVec<T> strToVector(const TString &s, const char sep) {
    TVec<T> v;
    TString buf;
    const auto add = [&v,&buf] {
        if( buf.size() > 0 ) {
            std::stringstream ss(buf);
            T tmp;
            ss >> tmp;
            v.emplace_back( tmp );
            buf.clear();
        }
    };
    for( const char c : s ) {
        if( c != sep ) {
            buf.push_back(c);
        } else {
            add();
        }
    }
    add();
    return v;
}


template<typename T>
static TString vecToStr( CVec<T>& v, const char sep=':')  {
    TString s;
    for( auto i : v ) {
        if( s.size() > 0 ) { s += sep; };
        s += std::to_string(i);
    }
    return s;
};
