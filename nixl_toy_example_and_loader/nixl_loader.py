import os

# NIXL GDS
import nixl._utils as nixl_utils
import torch
from nixl._api import nixl_agent, nixl_agent_config


# ---- NIXL GDS manager (singleton) ----
class _GDSManager:
    def __init__(self):
        self.agent = None
        self.mem_type_cuda = None
        self._init_ok = False
        self._init()

    def _init(self):
        agent_config = nixl_agent_config(backends=[])
        agent = nixl_agent("GDSTester", agent_config)
        plugin_list = agent.get_plugin_list()
        assert "GDS" in plugin_list, "GDS plugin not found in NIXL"
        agent.create_backend("GDS")
        mem_types = agent.get_backend_mem_types("GDS")
        cuda_like = [
            mt
            for mt in mem_types
            if str(mt).upper() in ("CUDA", "GPU", "HBM", "VRAM_SEG")
        ]
        assert (
            len(cuda_like) > 0
        ), f"No CUDA/GPU/HBM mem type in GDS backend mem types: {mem_types}"
        self.mem_type_cuda = cuda_like[0]
        if self.mem_type_cuda == "VRAM_SEG":
            self.mem_type_cuda = "VRAM"
        self.agent = agent
        self._init_ok = True

    def gds_read(
        self,
        file_path: str,
        dst_ptr: int,
        nbytes: int,
        tag: str = "dst",
        file_offset: int = 0,
    ):
        assert self._init_ok and self.agent is not None
        fd = os.open(file_path, os.O_RDONLY)
        try:
            reg_descs = self.agent.get_reg_descs(
                [(dst_ptr, nbytes, 0, tag)], self.mem_type_cuda
            )
            assert self.agent.register_memory(reg_descs) is not None
            file_list = [(file_offset, nbytes, fd, "file")]
            file_descs = self.agent.register_memory(file_list, "FILE")
            assert file_descs is not None
            xfer_files = file_descs.trim()
            xfer_descs = self.agent.get_xfer_descs(
                [(dst_ptr, nbytes, 0)], self.mem_type_cuda
            )
            xh = self.agent.initialize_xfer("READ", xfer_descs, xfer_files, "GDSTester")
            if not xh:
                raise RuntimeError("NIXL initialize_xfer failed")
            state = self.agent.transfer(xh)
            assert state != "ERR", "NIXL transfer() returned ERR"
            done = False
            while not done:
                s = self.agent.check_xfer_state(xh)
                if s == "ERR":
                    raise RuntimeError("NIXL transfer entered ERR state")
                elif s == "DONE":
                    done = True
            self.agent.release_xfer_handle(xh)
            self.agent.deregister_memory(reg_descs)
            self.agent.deregister_memory(file_descs)
        finally:
            os.close(fd)


_gds_mgr = None


def get_gds_manager() -> _GDSManager:
    global _gds_mgr
    if _gds_mgr is None:
        _gds_mgr = _GDSManager()
    return _gds_mgr


def gds_read_file_into_tensor(file_path: str, tensor: torch.Tensor, offset: int = 0):

    assert tensor.is_cuda, "tensor must be on CUDA device"
    nbytes = tensor.numel() * tensor.element_size()
    get_gds_manager().gds_read(
        file_path, int(tensor.data_ptr()), nbytes, tag="tensor", file_offset=offset
    )
