from selfauth.watermark import KeySchedule


def test_key_schedule_is_deterministic_and_domain_separated():
    schedule = KeySchedule(bytes(range(32)))
    first = schedule.for_image("image-17")
    second = schedule.for_image("image-17")
    other = schedule.for_image("image-18")
    assert first == second
    assert first.latent != first.payload
    assert first != other
