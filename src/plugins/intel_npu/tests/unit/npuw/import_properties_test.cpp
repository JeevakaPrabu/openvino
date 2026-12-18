// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "import_properties.hpp"

#include <gtest/gtest.h>

#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "intel_npu/config/npuw.hpp"

namespace {

using namespace ov::npuw::import_props;

// A plugin which only answers get_property() with the given function
class FakePlugin final : public ov::IPlugin {
public:
    using Getter = std::function<ov::Any(const std::string&)>;

    explicit FakePlugin(Getter getter) : m_getter(std::move(getter)) {}

    std::shared_ptr<ov::ICompiledModel> compile_model(const std::shared_ptr<const ov::Model>&,
                                                      const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected call");
    }
    std::shared_ptr<ov::ICompiledModel> compile_model(const std::shared_ptr<const ov::Model>&,
                                                      const ov::AnyMap&,
                                                      const ov::SoPtr<ov::IRemoteContext>&) const override {
        OPENVINO_THROW("Unexpected call");
    }
    std::shared_ptr<ov::ICompiledModel> import_model(std::istream&, const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected call");
    }
    std::shared_ptr<ov::ICompiledModel> import_model(std::istream&,
                                                     const ov::SoPtr<ov::IRemoteContext>&,
                                                     const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected call");
    }
    std::shared_ptr<ov::ICompiledModel> import_model(const ov::Tensor&, const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected call");
    }
    std::shared_ptr<ov::ICompiledModel> import_model(const ov::Tensor&,
                                                     const ov::SoPtr<ov::IRemoteContext>&,
                                                     const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected call");
    }
    ov::SupportedOpsMap query_model(const std::shared_ptr<const ov::Model>&, const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected call");
    }
    void set_property(const ov::AnyMap&) override {}
    ov::Any get_property(const std::string& name, const ov::AnyMap&) const override {
        return m_getter(name);
    }
    bool is_property_supported(const std::string&, const ov::AnyMap&) const override {
        return false;
    }
    ov::SoPtr<ov::IRemoteContext> create_context(const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected call");
    }
    ov::SoPtr<ov::IRemoteContext> get_default_context(const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected call");
    }

private:
    Getter m_getter;
};

std::shared_ptr<const ov::IPlugin> make_plugin(FakePlugin::Getter getter) {
    return std::make_shared<FakePlugin>(std::move(getter));
}

const std::string kPerfCount = ov::enable_profiling.name();
const std::string kProfilingType = ov::intel_npu::profiling_type.name();
const std::string kPriority = ov::hint::model_priority.name();

const auto kInfer = [](const std::string&) -> ov::Any {
    return ov::intel_npu::ProfilingType::INFER;
};

struct NotSerializable {};

// Serializer round trip, as the blob does it
ov::Any through_blob(const ov::Any& value) {
    return ov::npuw::s11n::stringToAny(ov::npuw::s11n::anyToString(value));
}

TEST(ImportPropertiesTest, FilterKeepsOnlyApplicableProperties) {
    const ov::AnyMap props{{"NPUW_FOLD", "YES"},
                           {ov::cache_dir.name(), "d"},
                           {ov::intel_npu::export_raw_blob.name(), true},
                           {"NPU_TILES", 1},
                           {kProfilingType, "INFER"},
                           {kPerfCount, "YES"}};
    const auto result = filter_importable_properties(props, {"NPU_TILES"});
    EXPECT_EQ(result.size(), 2u);
    EXPECT_EQ(result.count(kProfilingType), 1u);
    EXPECT_EQ(result.count(kPerfCount), 1u);
}

TEST(ImportPropertiesTest, ProfilingTypeIsSavedOnlyWithEnabledPerfCount) {
    const auto plugin = make_plugin(kInfer);
    ov::AnyMap enabled{{kPerfCount, true}};
    add_effective_profiling_type(enabled, plugin);
    ASSERT_EQ(enabled.count(kProfilingType), 1u);
    EXPECT_EQ(through_blob(enabled.at(kProfilingType)).as<ov::intel_npu::ProfilingType>(),
              ov::intel_npu::ProfilingType::INFER);

    ov::AnyMap disabled{{kPerfCount, false}};
    add_effective_profiling_type(disabled, plugin);
    EXPECT_EQ(disabled.count(kProfilingType), 0u);
}

TEST(ImportPropertiesTest, SavedPerfCountIsReplayedOnlyWithItsProfilingType) {
    // legacy saved PERF_COUNT is not replayed, an explicit one given on import is
    const ov::AnyMap legacy{{kPerfCount, true}};
    EXPECT_EQ(merge_import_properties(legacy, {}, {}).count(kPerfCount), 0u);
    EXPECT_EQ(merge_import_properties(legacy, {{kPerfCount, true}}, {}).count(kPerfCount), 1u);
    // a pair saved by an export is kept
    const ov::AnyMap current{{kPerfCount, true}, {kProfilingType, std::string("INFER")}};
    EXPECT_EQ(merge_import_properties(current, {}, {}).size(), 2u);
}

TEST(ImportPropertiesTest, PriorityIsReportedOnlyWhenADeviceReceivedIt) {
    ov::AnyMap props{{kPriority, ov::hint::Priority::HIGH}};
    drop_unapplied_priority(props, {{"CPU", {}}, {"NPU", {{kPriority, "HIGH"}}}});
    EXPECT_EQ(props.count(kPriority), 1u);
    drop_unapplied_priority(props, {{"CPU", {}}});
    EXPECT_EQ(props.count(kPriority), 0u);
}

TEST(ImportPropertiesTest, TypedPriorityAndWorkloadTypeAreStoredAsStrings) {
    const ov::AnyMap props{{kPriority, ov::hint::Priority::LOW},
                           {ov::workload_type.name(), ov::WorkloadType::EFFICIENT}};
    const auto storable = to_storable_properties(props);
    for (const auto& [key, value] : storable) {
        EXPECT_TRUE(value.is<std::string>()) << key;
        // the existing STRING tag, nothing new in the serializer
        EXPECT_EQ(through_blob(value).as<std::string>(), value.as<std::string>()) << key;
    }
    EXPECT_EQ(through_blob(storable.at(kPriority)).as<ov::hint::Priority>(), ov::hint::Priority::LOW);
    EXPECT_EQ(through_blob(storable.at(ov::workload_type.name())).as<ov::WorkloadType>(), ov::WorkloadType::EFFICIENT);
}

TEST(ImportPropertiesTest, MergeOverridesSavedKeepsCompileTimeValuesAndDropsSavedPriority) {
    const ov::AnyMap saved{{ov::hint::num_requests.name(), 1}, {"NPU_TILES", 1}, {kPriority, ov::hint::Priority::LOW}};
    const ov::AnyMap import_time{{ov::hint::num_requests.name(), 4},
                                 {"NPU_TILES", 2},
                                 {"NPUW_FOLD", "NO"},
                                 {"bad", NotSerializable{}}};
    const auto merged = merge_import_properties(saved, import_time, {"NPU_TILES"});
    EXPECT_EQ(merged.size(), 2u);
    EXPECT_EQ(merged.at(ov::hint::num_requests.name()).as<int>(), 4);
    EXPECT_EQ(merged.at("NPU_TILES").as<int>(), 1);
}

TEST(ImportPropertiesTest, CompileTimePropertiesComeFromThePluginOrAreEmpty) {
    const auto listed = make_plugin([](const std::string& name) -> ov::Any {
        EXPECT_EQ(name, ov::intel_npu::compile_time_properties.name());
        return std::vector<std::string>{"NPU_TILES", "NPU_COMPILATION_MODE_PARAMS"};
    });
    EXPECT_EQ(get_compile_time_properties(listed),
              (std::unordered_set<std::string>{"NPU_TILES", "NPU_COMPILATION_MODE_PARAMS"}));

    // a plugin which can't tell: nothing is excluded, the import must not fail
    const auto throwing = make_plugin([](const std::string&) -> ov::Any {
        OPENVINO_THROW("unsupported");
    });
    EXPECT_TRUE(get_compile_time_properties(throwing).empty());
}

TEST(ImportPropertiesTest, NormalizeKeepsSerializableConvertsToStringAndDropsTheRest) {
    const ov::AnyMap props{{"int", 3},
                           {kPriority, ov::hint::Priority::HIGH},
                           // not known to the serializer, but has a string form
                           {"mode", ov::hint::ExecutionMode::ACCURACY},
                           {"bad", NotSerializable{}}};
    const auto result = normalize_import_properties(props);
    EXPECT_EQ(result.size(), 3u);
    EXPECT_EQ(result.at("int").as<int>(), 3);
    // the serializer has no tag for the typed priority, so it is kept in its string form
    ASSERT_TRUE(result.at(kPriority).is<std::string>());
    EXPECT_EQ(result.at(kPriority).as<ov::hint::Priority>(), ov::hint::Priority::HIGH);
    ASSERT_TRUE(result.at("mode").is<std::string>());
    EXPECT_EQ(result.at("mode").as<std::string>(), "ACCURACY");
    EXPECT_EQ(result.count("bad"), 0u);
    // whatever is kept can be stored in a blob
    for (const auto& [key, value] : result) {
        EXPECT_NO_THROW(through_blob(value)) << key;
    }
}

TEST(ImportPropertiesTest, AsEnabledReadsBoolsAndStrings) {
    EXPECT_EQ(as_enabled(ov::Any(true)), std::optional<bool>(true));
    EXPECT_EQ(as_enabled(ov::Any(false)), std::optional<bool>(false));
    EXPECT_EQ(as_enabled(ov::Any(std::string("YES"))), std::optional<bool>(true));
    EXPECT_EQ(as_enabled(ov::Any(std::string("NO"))), std::optional<bool>(false));
    EXPECT_EQ(as_enabled(ov::Any(NotSerializable{})), std::nullopt);
}

TEST(ImportPropertiesTest, LegacyProfilingIsDroppedOnlyWhenItCouldBeReplayedWrongly) {
    // disabled profiling is harmless to replay
    ov::AnyMap off{{kPerfCount, std::string("NO")}};
    drop_legacy_profiling(off);
    EXPECT_EQ(off.count(kPerfCount), 1u);

    // an unreadable value can't be replayed
    ov::AnyMap unreadable{{kPerfCount, NotSerializable{}}};
    drop_legacy_profiling(unreadable);
    EXPECT_EQ(unreadable.count(kPerfCount), 0u);

    // enabled without the profiling type: legacy
    ov::AnyMap legacy{{kPerfCount, std::string("YES")}};
    drop_legacy_profiling(legacy);
    EXPECT_EQ(legacy.count(kPerfCount), 0u);

    // enabled with its profiling type: kept
    ov::AnyMap paired{{kPerfCount, true}, {kProfilingType, std::string("MODEL")}};
    drop_legacy_profiling(paired);
    EXPECT_EQ(paired.size(), 2u);

    ov::AnyMap none{{"other", 1}};
    drop_legacy_profiling(none);
    EXPECT_EQ(none.size(), 1u);
}

TEST(ImportPropertiesTest, ChildDevicePropertiesLeaveOutCompileTimeOptions) {
    const std::unordered_map<std::string, ov::AnyMap> devices{{"NPU", {{"NPU_TILES", 1}, {kPerfCount, true}}},
                                                              {"CPU", {{kPerfCount, true}}}};
    const auto result = to_child_device_properties(devices, {"NPU_TILES"});
    ASSERT_EQ(result.size(), 2u);
    EXPECT_EQ(result.at("NPU").size(), 1u);
    EXPECT_EQ(result.at("NPU").count(kPerfCount), 1u);
    EXPECT_EQ(result.at("CPU").size(), 1u);
    // the input (the complete per-device config) is left as it is
    EXPECT_EQ(devices.at("NPU").size(), 2u);
}

TEST(ImportPropertiesTest, DeviceQuerySkipsDevicesWhichCantBeQueried) {
    int calls = 0;
    const auto result = query_devices_for_import({"NPU", "FOO", "CPU", "NPU"}, [&](const std::string& device) {
        if (device == "FOO") {
            OPENVINO_THROW("no such device");
        }
        // the first result is kept for a repeated device
        return std::unordered_map<std::string, ov::AnyMap>{{device, {{"call", ++calls}}}};
    });
    ASSERT_EQ(result.size(), 2u);
    EXPECT_EQ(result.count("FOO"), 0u);
    EXPECT_EQ(result.at("NPU").at("call").as<int>(), 1);
    EXPECT_EQ(result.count("CPU"), 1u);
}

TEST(ImportPropertiesTest, ImportFallsBackToTheLegacyConfigOnlyWhenSomethingCanBeDropped) {
    const ov::AnyMap forwarded{{kPerfCount, true}, {"NPU_RUN_INFERENCES_SEQUENTIALLY", "YES"}};

    // the device accepts the forwarded properties: a single attempt
    int attempts = 0;
    EXPECT_EQ(import_with_fallback(
                  [&](const ov::AnyMap& cfg) {
                      ++attempts;
                      return static_cast<int>(cfg.size());
                  },
                  forwarded,
                  "NPU"),
              2);
    EXPECT_EQ(attempts, 1);

    // the device refuses them: retry with the NPUW-only config
    attempts = 0;
    ov::AnyMap retried;
    EXPECT_EQ(import_with_fallback(
                  [&](const ov::AnyMap& cfg) {
                      ++attempts;
                      if (cfg.count(kPerfCount) != 0) {
                          OPENVINO_THROW("option is not supported");
                      }
                      retried = cfg;
                      return 7;
                  },
                  forwarded,
                  "NPU"),
              7);
    EXPECT_EQ(attempts, 2);
    ASSERT_EQ(retried.size(), 1u);
    EXPECT_EQ(retried.count("NPU_RUN_INFERENCES_SEQUENTIALLY"), 1u);

    // nothing to drop (or an unrelated failure): the original error is reported, no retry
    attempts = 0;
    EXPECT_THROW(import_with_fallback(
                     [&](const ov::AnyMap&) -> int {
                         ++attempts;
                         OPENVINO_THROW("corrupted blob");
                     },
                     ov::AnyMap{{"NPU_RUN_INFERENCES_SEQUENTIALLY", "YES"}},
                     "NPU"),
                 ov::Exception);
    EXPECT_EQ(attempts, 1);

    // a failure which persists without the forwarded properties is reported as well
    attempts = 0;
    EXPECT_THROW(import_with_fallback(
                     [&](const ov::AnyMap&) -> int {
                         ++attempts;
                         OPENVINO_THROW("corrupted blob");
                     },
                     forwarded,
                     "NPU"),
                 ov::Exception);
    EXPECT_EQ(attempts, 2);
}

TEST(ImportPropertiesTest, PluginDefaultIsReportedForTheRuntimeOnlyOptions) {
    EXPECT_TRUE(reports_plugin_default(ov::intel_npu::turbo.name()));
    EXPECT_TRUE(reports_plugin_default(ov::workload_type.name()));
    EXPECT_TRUE(reports_plugin_default(ov::intel_npu::profiling_type.name()));
    EXPECT_FALSE(reports_plugin_default(ov::enable_profiling.name()));
}

TEST(ImportPropertiesTest, ExportedPropertiesCarryTheProfilingTypeAndStoreTypedValuesAsStrings) {
    const auto plugin = make_plugin(kInfer);
    const ov::AnyMap props{{kPerfCount, true}, {kPriority, ov::hint::Priority::LOW}};

    const auto exported = make_exported_properties(props, plugin);
    EXPECT_EQ(exported.count(kProfilingType), 1u);
    EXPECT_TRUE(exported.at(kPriority).is<std::string>());
}

}  // namespace
