def test_wisig_star_b_recipe_keeps_the_registered_mechanisms():
    from experiments.pamf_lora_main.star_b_reference import recipe

    cfg = recipe()
    assert cfg.epochs == 100
    assert cfg.cross_rx_identity_weight == 0.20
    assert cfg.labeled_ce_floor == 0.30
    assert cfg.pseudo_threshold == 0.90
    assert cfg.pseudo_weight == 9.0
    assert cfg.pseudo_sg_weight == 0.45
