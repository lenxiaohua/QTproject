// ============================================================================
//  CatalogRepo.h —— 数据集、类别、上传批次
//
//  三个设计点：
//   1. 类别只认 dataset_class 这一份真相。data.yaml 由 buildDataYaml() 生成，
//      不再手写 yaml 去和代码对拍 —— 这是防 class id 错位的根本手段。
//   2. class_id 一旦写入不可修改，只允许改名字/颜色；要换类别体系就新建数据集。
//   3. 上传批次记录 scanned/imported/dup 三个数，6004 张里那 3014 张重复有据可查。
// ============================================================================

#pragma once

#include "Entities.h"

#include <QString>
#include <QVector>

#include <optional>

class CatalogRepo {
public:
    // ---- 数据集 ----
    static QVector<Dataset>       datasets(bool includeArchived = false);
    static std::optional<Dataset> datasetById(int id);
    static std::optional<Dataset> datasetByName(const QString& name);
    static int  insertDataset(Dataset& d);
    static bool updateDataset(const Dataset& d);
    static bool setDatasetStatus(int id, const QString& status);
    static bool archiveDataset(int id) { return setDatasetStatus(id, QStringLiteral("archived")); }
    static bool refreshCounters(int datasetId);   // 重算 image_count / labeled_count / nc

    // ---- 类别 ----
    static QVector<DatasetClass>       classes(int datasetId);
    static std::optional<DatasetClass> classByClassId(int datasetId, int classId);
    static int  addClass(DatasetClass& c);        // class_id 留 -1 时自动取 MAX+1
    static bool updateClass(int rowId, const QString& name, const QString& color,
                            const QString& description);
    static bool removeClass(int rowId);           // 已被 bbox 引用时拒绝

    // ---- data.yaml ----
    static QString buildDataYaml(int datasetId);  // 生成文本，不落盘
    static bool    writeDataYaml(int datasetId, const QString& yamlPath);

    // ---- 上传批次 ----
    static int  beginImport(ImportBatch& b);
    static bool finishImport(int batchId, int importedCount, int dupCount,
                             const QString& note, bool success = true);
    static QVector<ImportBatch> batches(int datasetId);
};
