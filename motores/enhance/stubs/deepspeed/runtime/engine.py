class DeepSpeedEngine:  # só existe para a herança em resemble_enhance.utils.engine
    def __init__(self, *args, **kwargs):
        raise RuntimeError("DeepSpeed indisponível: este ambiente é só para inferência")
