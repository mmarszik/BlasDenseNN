#pragma once

#include <stdexcept>
#include "src/misc/string.h"
#include "src/misc/vector.h"
#include "src/misc/utils.h"


template<typename T> static T getArgCore( CString& from ) { (void)from; static_assert( false , "" ) ; return T(); }
template<>           int getArgCore<int>( CString& from ) {return std::stoi(from); }
template<>           unsigned long getArgCore<unsigned long>( CString& from ) {return std::stoul(from); }
template<>           unsigned long long getArgCore<unsigned long long>( CString& from ) {return std::stoull(from); }
template<>           long getArgCore<long>( CString& from ) {return std::stol(from); }
template<>           long long getArgCore<long long>( CString& from ) {return std::stoll(from); }
template<>           char getArgCore<char>( CString& from ) { if( from.size() != 1 ) { throw std::runtime_error( TString("invalid separator: ") + from); } return from[0]; }
template<>           TVec<std::size_t> getArgCore<TVec<std::size_t>>( CString& from ) {return strToVector<std::size_t>(from,':'); }
template<>           bool getArgCore<bool>( CString& from ) {return std::stoll(from) != 0; }
template<>           float getArgCore<float>( CString& from ) {return std::stof(from); }
template<>           double getArgCore<double>( CString& from ) {return std::stod(from); }
template<>           TString getArgCore<TString>( CString& from ) {return trim(from); }


template<typename T>
static bool getArg( const TString& name, const TString& arg, T& to, const char sep='=' ) {
    const auto p = arg.find(sep,0);
    if( p == TString::npos ) {
        throw std::runtime_error("unknown format of command line arg: " + arg );
    }
    if( lower( trim( arg.substr(0,p) ) ) != lower(trim(name)) ) {
        return false;
    }
    to = getArgCore<T>( arg.substr(p+1) );
    return true;
}


#define  GET_CMDLINE_ARG( __name__ )                                                  \
if( getArg<decltype(args.__name__)>( #__name__ , argv[i], args.__name__ , '=') )  {   \
        if( repeat.contains( #__name__ ) ) {                                        \
            throw std::runtime_error(TString("repeat command line arg: ") + #__name__ );                \
    }                                                                             \
    repeat.insert( #__name__ );                                                     \
    continue;                                                                         \
}


#define  GET_DATA_ARG( __name__ )                                                     \
if( getArg<decltype(data.__name__)>( #__name__ , line, data.__name__ , ':') )  {      \
        if( repeat.contains( #__name__ ) ) {                                        \
            throw std::runtime_error(TString("repeat arg: ") + #__name__ );           \
    }                                                                                 \
    repeat.insert( #__name__ );                                                     \
    continue;                                                                         \
}


#define  EXISTS_ARG( __name__ )                                       \
if( ! repeat.contains( #__name__ ) ) {                            \
    throw std::runtime_error(TString("not arg: ") + #__name__ );  \
}

#define  EXISTS_ARG2( __name__ , __message__ )                    \
if( ! repeat.contains( #__name__ ) ) {                            \
        throw std::runtime_error( __message__ );  \
}



