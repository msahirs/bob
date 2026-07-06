__all__ = ["DFSPH"]


def __getattr__(name: str):
    if name == "DFSPH":
        from .dfsph import DFSPH

        return DFSPH
    raise AttributeError(name)
