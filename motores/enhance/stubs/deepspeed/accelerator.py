class _Accel:
    def communication_backend_name(self):
        return "gloo"


def get_accelerator():
    return _Accel()
