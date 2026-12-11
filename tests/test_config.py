from selfauth.config import generation_kwargs, inversion_kwargs, load_config


def test_family_aware_adapter_kwargs():
    flux = {
        "model": {"family": "flux"},
        "generation": {"steps": 5, "guidance_scale": 3.5},
        "inversion": {"steps": 5, "prompt": "", "guidance_scale": 3.5, "gamma": 0.25},
    }
    assert generation_kwargs(flux) == {"steps": 5, "guidance_scale": 3.5}
    assert inversion_kwargs(flux)["gamma"] == 0.25
    sd21 = {**flux, "model": {"family": "sd21"}}
    assert "gamma" not in inversion_kwargs(sd21)


def test_config_includes_are_merged_and_local_values_win(tmp_path):
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "shared.yaml").write_text(
        "localization:\n  threshold: 0.29\nwatermark:\n  message_length: 64\n"
    )
    (configs / "model.yaml").write_text(
        "include: shared.yaml\n"
        "watermark:\n  message_length: 256\n  sigma_map: assets/sigma.npy\n"
    )
    config = load_config(configs / "model.yaml")
    assert config["localization"]["threshold"] == 0.29
    assert config["watermark"]["message_length"] == 256
    assert config["watermark"]["sigma_map"] == str(
        (tmp_path / "assets" / "sigma.npy").resolve()
    )
