_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k5.py"]

# 10-shot keeps the original GFS-VL registration protocol: same regis seeds
# (10/20/30/40/50), same class order, same no-replacement scan sampling; only
# k_shot changes from 1 or 5 to 10.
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
