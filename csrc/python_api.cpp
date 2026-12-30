#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "buffers/base.hpp"
#include "buffers/bucket.hpp"
#include "buffers/engram.hpp"
#include "buffers/ep.hpp"
#include "buffers/pp.hpp"
#include "comm/api.hpp"
#include "runtime/jit.hpp"
#include "utils/event.hpp"

#ifndef TORCH_EXTENSION_NAME
#define TORCH_EXTENSION_NAME _C
#endif

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    namespace py = pybind11;
    using namespace deep_ep;

    m.doc() = "DeepEP communication buffers (Ascend)";
    config::register_apis(m);
    m.attr("topk_idx_t") = py::cast(torch::kInt64);

    py::class_<EventHandle>(m, "EventHandle")
        .def(py::init<>())
        .def("current_stream_wait", &EventHandle::current_stream_wait);

    comm::register_apis(m);
    base::register_apis(m);

    py::class_<EPBuffer, BufferBase>(m, "EPBuffer")
        .def(py::init<int, int, comm::ProcessGroup, int64_t, int64_t, bool, int, int, bool>())
        .def_readonly("context", &EPBuffer::context)
        .def_readonly("lb_storage", &EPBuffer::lb_storage)
        .def("reset", &EPBuffer::reset)
        .def("resize", &EPBuffer::resize)
        .def("lb_get_redundancy_mapping", &EPBuffer::lb_get_redundancy_mapping)
        .def("lb_prefetch_weights", &EPBuffer::lb_prefetch_weights)
        .def("lb_reduce_grads", &EPBuffer::lb_reduce_grads)
        .def("dispatch", &EPBuffer::dispatch)
        .def("combine", &EPBuffer::combine);

    py::class_<PPBuffer, BufferBase>(m, "PPBuffer")
        .def(py::init<int, int, comm::ProcessGroup, int64_t, int, bool, int, bool>())
        .def_readonly("context", &PPBuffer::context)
        .def_readonly("storage", &PPBuffer::storage)
        .def("send", &PPBuffer::send)
        .def("recv", &PPBuffer::recv);

    m.attr("tiered_engram_abi_version") = 2;
#ifdef DEEP_EP_BUILD_ID
#define EP_STRINGIFY_INNER(value) #value
#define EP_STRINGIFY(value) EP_STRINGIFY_INNER(value)
    m.attr("tiered_build_id") = EP_STRINGIFY(DEEP_EP_BUILD_ID);
#else
    m.attr("tiered_build_id") = "local";
#endif
    m.def("get_engram_image_size", [](const std::vector<int>& rows, int ranks, int hidden, int packs) {
        return EngramImageLayout(rows, ranks, hidden, packs).bytes;
    });

    py::class_<EngramBuffer, BufferBase>(m, "EngramBuffer")
        .def(py::init<int, int, comm::ProcessGroup, int64_t, int64_t, bool, int, bool>())
        .def_readonly("context", &EngramBuffer::context)
        .def("probe_tiered", &EngramBuffer::probe_tiered)
        .def("set_tiered_config", &EngramBuffer::set_tiered_config)
        .def("write_tiered", &EngramBuffer::write_tiered, py::call_guard<py::gil_scoped_release>())
        .def("register_tiered", &EngramBuffer::register_tiered, py::call_guard<py::gil_scoped_release>())
        .def("abort_tiered_init", &EngramBuffer::abort_tiered_init, py::call_guard<py::gil_scoped_release>())
        .def("fetch_tiered_layer", &EngramBuffer::fetch_tiered_layer)
        .def("set_config", &EngramBuffer::set_config)
        .def("get_storage_tensors", &EngramBuffer::get_storage_tensors)
        .def("write", &EngramBuffer::write)
        .def("fetch", &EngramBuffer::fetch);

    py::class_<BucketBuffer, BufferBase>(m, "BucketBuffer")
        .def(py::init<int64_t, bool, int, bool>())
        .def_readonly("contexts", &BucketBuffer::contexts)
        .def_readonly("storage", &BucketBuffer::storage)
        .def_property_readonly("active", &BucketBuffer::is_active)
        .def("invalidate", &BucketBuffer::invalidate)
        .def("configure", &BucketBuffer::configure)
        .def("send_recv", &BucketBuffer::send_recv)
        .def("reduce_scatter", &BucketBuffer::reduce_scatter)
        .def("all_reduce", &BucketBuffer::all_reduce)
        .def("all_gather", &BucketBuffer::all_gather)
        .def("ring_send_recv", &BucketBuffer::ring_send_recv);

    m.def("calculate_ep_buffer_size", &EPBuffer::calculate_buffer_size);
    m.def("get_num_allocation_alignment", []() {
        return kNumAllocationAlignmentBytes;
    });
    m.def("get_num_tma_alignment", []() {
        return kNumTMAAlignmentBytes;
    });
    m.def("get_num_rdma_alignment", []() {
        return kNumRDMAAlignmentBytes;
    });
}
