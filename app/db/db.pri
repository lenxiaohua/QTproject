# =============================================================================
#  db.pri —— 在 Qt 工程里一行接入数据层
#
#  用法（在你的 .pro 里）：
#      include(app/db/db.pri)      # 路径按你的 .pro 位置调整
#
#  注意：schema.sql 通过 db.qrc 打包成 :/db/schema.sql，
#        Db::initSchema() 默认就是这个路径，部署时不用带 sql 文件。
# =============================================================================

QT += sql

INCLUDEPATH += $$PWD

HEADERS += \
    $$PWD/Db.h \
    $$PWD/Entities.h \
    $$PWD/UserRepo.h \
    $$PWD/CatalogRepo.h \
    $$PWD/ImageRepo.h \
    $$PWD/TrainRepo.h \
    $$PWD/InferRepo.h \
    $$PWD/StatRepo.h

SOURCES += \
    $$PWD/Db.cpp \
    $$PWD/UserRepo.cpp \
    $$PWD/CatalogRepo.cpp \
    $$PWD/ImageRepo.cpp \
    $$PWD/TrainRepo.cpp \
    $$PWD/InferRepo.cpp \
    $$PWD/StatRepo.cpp

RESOURCES += $$PWD/db.qrc
