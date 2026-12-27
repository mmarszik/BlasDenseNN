TEMPLATE = app
CONFIG += console c++20
CONFIG -= app_bundle
CONFIG -= qt

QMAKE_CXXFLAGS += -fopenmp
LIBS += -fopenmp

SOURCES += \
        src/args/args.cpp \
        src/core/aalloc.cpp \
        src/core/dense_layer.cpp \
        src/core/network.cpp \
        src/data/data.cpp \
        src/data/row.cpp \
        src/data/rows_idx.cpp \
        src/data/vals_map.cpp \
        src/main.cpp \
        src/misc/rnd.cpp \
        src/misc/string.cpp \
        src/misc/utils.cpp \
        src/misc/vector.cpp \
        src/sand_box.cpp

unix:!macx: LIBS += -L/usr/lib/x86_64-linux-gnu/openblas-pthread/  -lopenblas

INCLUDEPATH += /usr/include/x86_64-linux-gnu/openblas-pthread/

#unix:!macx: PRE_TARGETDEPS += /usr/lib/x86_64-linux-gnu/openblas-pthread/libopenblas.a

HEADERS += \
    src/args/args.h \
    src/args/get_arg.h \
    src/core/aalloc.h \
    src/core/dense_layer.h \
    src/core/network.h \
    src/data/data.h \
    src/data/row.h \
    src/data/rows_idx.h \
    src/data/vals_map.h \
    src/data/defs.h \
    src/defs.h \
    src/misc/rnd.h \
    src/misc/string.h \
    src/misc/utils.h \
    src/misc/vector.h \
    src/sand_box.h
