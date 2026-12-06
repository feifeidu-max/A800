_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k5_rcpl.py"]

# Strict 10-shot extension of the original 1-shot / 5-shot registration split.
k_shot = 10

data = dict(
    _delete_=False,
    train=dict(k_shot=k_shot),
    regis1=dict(k_shot=k_shot),
    regis2=dict(k_shot=k_shot),
    regis3=dict(k_shot=k_shot),
    regis4=dict(k_shot=k_shot),
    regis5=dict(k_shot=k_shot),
)
