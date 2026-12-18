// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

// Helpers which decide what happens to the properties of core.import_model() for an NPUW blob:
// which of them reach the submodels, which are remembered by the compiled model, and how they are
// stored when the model is exported again. Kept header-only and free of the CompiledModel state,
// so they can be unit tested without a device.

#include <exception>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "intel_npu/config/npuw.hpp"
#include "intel_npu/npu_private_properties.hpp"
#include "logging.hpp"
#include "openvino/runtime/icompiled_model.hpp"
#include "openvino/runtime/icore.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "openvino/runtime/iplugin.hpp"
#include "openvino/runtime/properties.hpp"

namespace ov {
namespace npuw {
namespace import_props {

// Properties which only make sense for the top-level import itself, or which control the format of
// the blob a submodel exports, and so must not reach the submodels. NPU_EXPORT_RAW_BLOB is the
// latter: the NPUW container is made of the submodels' default (metadata carrying) blobs, so a raw
// child blob would make the next export unreadable.
inline bool is_top_level_import_property(const std::string& key) {
    static const std::unordered_set<std::string> top_level_only = {ov::cache_encryption_callbacks.name(),
                                                                   ov::cache_dir.name(),
                                                                   ov::weights_path.name(),
                                                                   ov::loaded_from_cache.name(),
                                                                   ov::hint::compiled_blob.name(),
                                                                   ov::hint::model.name(),
                                                                   ov::device::id.name(),
                                                                   ov::device::priorities.name(),
                                                                   ov::intel_npu::use_npuw.name(),
                                                                   ov::intel_npu::compiler_type.name(),
                                                                   ov::internal::model_sharing_context.name(),
                                                                   ov::intel_npu::export_raw_blob.name()};
    return top_level_only.count(key) != 0;
}

// Options of the NPU plugin which have no effect on an imported model.
// If the plugin can't tell, none is excluded.
inline std::unordered_set<std::string> get_compile_time_properties(const std::shared_ptr<const ov::IPlugin>& plugin) {
    try {
        const auto keys = plugin->get_property(ov::intel_npu::compile_time_properties.name(), ov::AnyMap{})
                              .as<std::vector<std::string>>();
        return {keys.begin(), keys.end()};
    } catch (const std::exception& ex) {
        LOG_WARN("Can't query the plugin's compile-time properties, applying all import properties: " << ex.what());
        return {};
    }
}

// Select the import-time properties which are applied to an imported NPUW blob and its submodels:
// everything except NPUW options (they are baked into the blob), the top-level-only properties and
// the compile-time-only options of the plugin (the blob keeps the values it was compiled with).
// What remains is further filtered per device by get_properties_per_device().
inline ov::AnyMap filter_importable_properties(const ov::AnyMap& properties,
                                               const std::unordered_set<std::string>& compile_time_properties) {
    ov::AnyMap result;
    for (const auto& [key, value] : properties) {
        if (key.find("NPUW") == key.npos && !is_top_level_import_property(key) &&
            compile_time_properties.count(key) == 0) {
            result[key] = value;
        }
    }
    return result;
}

// Values of the import properties are stored in the blob when the model is exported again, so
// each one must be representable by ov::npuw::s11n::anyToString(). A value of another type is
// replaced by its string form, which the property getters parse back with as<T>().
inline ov::AnyMap normalize_import_properties(const ov::AnyMap& properties) {
    ov::AnyMap result;
    for (const auto& [key, value] : properties) {
        try {
            ov::npuw::s11n::anyToString(value);
            result[key] = value;
            continue;
        } catch (const std::exception&) {
            // fall through to the string conversion
        }
        std::string str;
        try {
            str = value.as<std::string>();
        } catch (const std::exception&) {
            str.clear();
        }
        if (str.empty()) {
            LOG_WARN("Import property '" << key << "' has a type which can't be stored in the blob, ignoring it");
        } else {
            result[key] = ov::Any(str);
        }
    }
    return result;
}

// PERF_COUNT may be a bool or a string such as "YES"; nullopt when the value can't be read
inline std::optional<bool> as_enabled(const ov::Any& value) {
    try {
        return value.as<bool>();
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

// Remember the profiling mode a saved PERF_COUNT was meant for. With NPU_PROFILING_TYPE=INFER the
// plugin compiles the graph without layer instrumentation even when PERF_COUNT=YES, while the
// default (MODEL) mode needs an instrumented graph. Replaying PERF_COUNT=YES on a Core with another
// default mode would make the submodels reject their graph at inference. The mode comes from the
// plugin (the compile-time Core state) and is only added when it isn't saved already.
inline void add_effective_profiling_type(ov::AnyMap& props, const std::shared_ptr<const ov::IPlugin>& plugin) {
    const auto perf_count = props.find(ov::enable_profiling.name());
    if (perf_count == props.end() || props.count(ov::intel_npu::profiling_type.name()) != 0 ||
        !as_enabled(perf_count->second).value_or(false)) {
        return;
    }
    try {
        props[ov::intel_npu::profiling_type.name()] =
            ov::Any(plugin->get_property(ov::intel_npu::profiling_type.name(), ov::AnyMap{}).as<std::string>());
    } catch (const std::exception& ex) {
        LOG_WARN("Can't save the profiling type with PERF_COUNT: " << ex.what());
    }
}

// Blobs exported before add_effective_profiling_type() existed hold PERF_COUNT without the
// profiling mode it was compiled for. Such a blob may come from NPU_PROFILING_TYPE=INFER, where
// the graph has no layer instrumentation, and replaying PERF_COUNT=YES on a Core in the default
// MODEL mode makes the submodels throw at inference ("Model was not compiled with profiling
// enabled"). These blobs imported fine before the saved PERF_COUNT was replayed at all (just
// without counters), so keep that behavior: a saved PERF_COUNT=YES without a saved profiling type
// is dropped. It has to run on the saved properties only, before the import-time ones are merged,
// so an explicit PERF_COUNT given on import is still applied.
inline void drop_legacy_profiling(ov::AnyMap& saved_props) {
    const auto perf_count = saved_props.find(ov::enable_profiling.name());
    if (perf_count == saved_props.end() || saved_props.count(ov::intel_npu::profiling_type.name()) != 0) {
        return;
    }
    // replaying "off" is harmless, an unreadable value can't be replayed
    if (const auto enabled = as_enabled(perf_count->second); enabled.has_value() && !*enabled) {
        return;
    }
    saved_props.erase(perf_count);
}

// The model priority is only reported when some submodel device actually received it (the
// setter does the same), e.g. a CPU-only blob ignores it. 'devices' maps a device name to the
// properties it was imported with.
inline void drop_unapplied_priority(ov::AnyMap& props, const std::unordered_map<std::string, ov::AnyMap>& devices) {
    const auto& key = ov::hint::model_priority.name();
    if (props.count(key) == 0) {
        return;
    }
    for (const auto& [device, device_props] : devices) {
        if (device_props.count(key) != 0) {
            return;
        }
    }
    props.erase(key);
}

// The blob stores the values through the NPUW Any serializer, which has no case for ov::hint::Priority
// and ov::WorkloadType (exporting one used to throw). They are written in their string form, which
// the serializer and every reader already know, so the blob layout is not extended with new tags.
// The getters parse the strings back with as<T>().
inline ov::AnyMap to_storable_properties(const ov::AnyMap& properties) {
    ov::AnyMap result;
    for (const auto& [key, value] : properties) {
        if (value.is<ov::hint::Priority>() || value.is<ov::WorkloadType>()) {
            result[key] = ov::Any(value.as<std::string>());
        } else {
            result[key] = value;
        }
    }
    return result;
}

// The properties a blob is imported with: the saved ones overridden by the import-time ones.
// The order matters, and is the reason this is one function:
//  1. the saved priority is dropped (the submodels are imported with the default one, so the
//     saved value would be reported without being used);
//  2. a legacy saved PERF_COUNT is dropped, before the import-time values can supply their own;
//  3. the import-time values are filtered and made storable, then override the saved ones.
inline ov::AnyMap merge_import_properties(ov::AnyMap saved,
                                          const ov::AnyMap& import_time,
                                          const std::unordered_set<std::string>& compile_time_properties) {
    saved.erase(ov::hint::model_priority.name());
    drop_legacy_profiling(saved);
    for (auto&& [key, value] :
         normalize_import_properties(filter_importable_properties(import_time, compile_time_properties))) {
        saved[key] = std::move(value);
    }
    return saved;
}

// The per-device properties which the submodels are imported with: the compile-time options are
// left out, so the options the blob was compiled with are not sent to them again.
inline std::unordered_map<std::string, ov::AnyMap> to_child_device_properties(
    const std::unordered_map<std::string, ov::AnyMap>& devices,
    const std::unordered_set<std::string>& compile_time_properties) {
    std::unordered_map<std::string, ov::AnyMap> result;
    for (const auto& [device, props] : devices) {
        result[device] = filter_importable_properties(props, compile_time_properties);
    }
    return result;
}

// Query the properties of every given device with 'query' (device -> per-device property maps). A
// device which can't be queried is skipped with a warning, so this never throws. The first result
// is kept for a repeated device name.
template <typename Query>
inline std::unordered_map<std::string, ov::AnyMap> query_devices_for_import(const std::vector<std::string>& devices,
                                                                            const Query& query) {
    std::unordered_map<std::string, ov::AnyMap> result;
    for (const auto& device : devices) {
        try {
            for (auto&& [name, props] : query(device)) {
                result.emplace(name, std::move(props));
            }
        } catch (const std::exception& ex) {
            LOG_WARN("Can't query the properties of '" << device << "' for the import: " << ex.what());
        }
    }
    return result;
}

// The config a submodel was imported with before the saved/import-time properties were forwarded:
// only the option NPUW itself needs.
inline ov::AnyMap legacy_child_import_config(const ov::AnyMap& config) {
    ov::AnyMap result;
    if (const auto it = config.find("NPU_RUN_INFERENCES_SEQUENTIALLY"); it != config.end()) {
        result.insert(*it);
    }
    return result;
}

// Import a submodel with the forwarded properties. If the device refuses them (e.g. a saved runtime
// option that this driver or platform doesn't support), retry with the legacy config, so a blob which
// used to import keeps doing so. 'importer' takes the config and returns the compiled model. The
// error of the retry is the one reported, and nothing is retried when there is nothing to drop.
template <typename Importer>
inline auto import_with_fallback(const Importer& importer, const ov::AnyMap& config, const std::string& device) {
    try {
        return importer(config);
    } catch (const std::exception& ex) {
        const auto legacy = legacy_child_import_config(config);
        if (legacy.size() == config.size()) {
            throw;
        }
        LOG_WARN("Importing a submodel on '" << device << "' with the forwarded properties failed (" << ex.what()
                                             << "), retrying without them");
        return importer(legacy);
    }
}

// Import a submodel blob on 'device' (see import_with_fallback())
inline ov::SoPtr<ov::ICompiledModel> import_child_model(const std::shared_ptr<const ov::IPlugin>& plugin,
                                                        const std::string& blob,
                                                        const std::string& device,
                                                        const ov::AnyMap& config) {
    return import_with_fallback(
        [&](const ov::AnyMap& cfg) {
            std::stringstream stream(blob, std::ios::in | std::ios::out | std::ios::binary);
            return plugin->get_core()->import_model(stream, device, cfg);
        },
        config,
        device);
}

// Runtime properties of a compiled model which are reported even when nothing was given at
// compile/import time: the plugin's value is returned then
inline bool reports_plugin_default(const std::string& key) {
    return key == ov::intel_npu::turbo.name() || key == ov::workload_type.name() ||
           key == ov::intel_npu::profiling_type.name();
}

// The properties written into the blob on export
inline ov::AnyMap make_exported_properties(ov::AnyMap props, const std::shared_ptr<const ov::IPlugin>& plugin) {
    add_effective_profiling_type(props, plugin);
    return to_storable_properties(props);
}

}  // namespace import_props
}  // namespace npuw
}  // namespace ov
