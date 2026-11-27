class Registry(dict):
    """
    A name -> module/class map, used as a decorator:

        BACKBONES = Registry()

        @BACKBONES.register("YOLO26")
        class YOLO26Backbone(nn.Module): ...
    """

    def register(self, name):
        def decorator(fn):
            assert name not in self, f"{name} is already registered"
            self[name] = fn
            return fn
        return decorator
