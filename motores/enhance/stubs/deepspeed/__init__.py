"""Stub mínimo do DeepSpeed (não roda no Windows). O resemble-enhance só o usa para TREINO;
na inferência bastam estes nomes existirem."""


def init_distributed(*args, **kwargs):
    return None


class DeepSpeedConfig:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("DeepSpeed indisponível: este ambiente é só para inferência")
