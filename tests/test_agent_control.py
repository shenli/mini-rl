from concurrent.futures import Future

import pytest

import time

from mini_rl.agent_concurrent import (
    GenerationRequest,
    remove_cancelled_requests,
)

from test_agent_async import (
    make_runtime,
    WeightSnapshot
)

from mini_rl.agent_control import (
    AdmissionBudget,
    CancellationToken,
    RolloutCancelled,
    collect_group_results,
)


def test_cancellation_token():
    """Cancellation is permanent and idempotent."""
    token = CancellationToken()

    assert not token.cancelled

    token.checkpoint()

    token.cancel()
    token.cancel()

    assert token.cancelled

    with pytest.raises(RolloutCancelled):
        token.checkpoint()


@pytest.mark.parametrize(
    "trainer_version,rollout_version,expected",
    [
        (0, 0, 4),
        (1, 0, 2),
        (2, 0, 0),
        (3, 0, 0),
    ],
)
def test_admission_budget(
    trainer_version,
    rollout_version,
    expected,
):
    """The admission budget shrinks as policy lag increases."""
    budget = AdmissionBudget(
        groups_per_step=2,
        max_policy_lag=1,
    )

    assert budget.limit(
        trainer_version,
        rollout_version,
    ) == expected


def test_admission_budget_counts_training_lease():
    """Training groups must not release admission credits early."""
    budget = AdmissionBudget(
        groups_per_step=2,
        max_policy_lag=1,
    )

    # Four outstanding groups in total.
    assert not budget.can_admit(
        trainer_version=0,
        rollout_version=0,
        ready=0,
        active=2,
        training=2,
    )

    # The training batch has finished without updating
    # the policy, so its admission credits are released.
    assert budget.can_admit(
        trainer_version=0,
        rollout_version=0,
        ready=0,
        active=2,
        training=0,
    )


def test_zero_lag_admission_budget():
    """Zero lag allows only one training batch of work."""
    budget = AdmissionBudget(
        groups_per_step=2,
        max_policy_lag=0,
    )

    assert budget.limit(0, 0) == 2

    assert not budget.can_admit(
        trainer_version=0,
        rollout_version=0,
        ready=0,
        active=0,
        training=2,
    )


def test_collect_completed_group():
    """A successful group preserves every trajectory result."""
    first = Future()
    second = Future()

    first.set_result("trajectory-0")
    second.set_result("trajectory-1")

    assert collect_group_results(
        (first, second)
    ) == (
        "trajectory-0",
        "trajectory-1",
    )


def test_collect_cancelled_group():
    """A partially cancelled group must be discarded entirely."""
    first = Future()
    second = Future()

    first.set_result("completed-trajectory")

    second.set_exception(
        RolloutCancelled("cancelled")
    )

    assert collect_group_results(
        (first, second)
    ) is None


def test_collect_unfinished_group():
    """Never release resources for an unfinished group."""
    first = Future()
    second = Future()

    first.set_result("completed")

    with pytest.raises(
        RuntimeError,
        match="unfinished",
    ):
        collect_group_results(
            (first, second)
        )


def test_cancellation_does_not_hide_backend_error():
    """Unexpected execution failures must remain visible."""
    first = Future()
    second = Future()

    first.set_exception(
        RolloutCancelled("cancelled")
    )

    second.set_exception(
        RuntimeError("backend failure")
    )

    with pytest.raises(
        RuntimeError,
        match="backend failure",
    ):
        collect_group_results(
            (first, second)
        )


def test_remove_cancelled_generation_requests():
    """Cancelled queued requests must not enter inference."""
    cancelled_token = CancellationToken()
    active_token = CancellationToken()

    cancelled_token.cancel()

    cancelled_request = GenerationRequest(
        prefix=(1, 2, 3),
        result=Future(),
        submitted_at=time.perf_counter(),
        cancellation=cancelled_token,
    )

    active_request = GenerationRequest(
        prefix=(4, 5, 6),
        result=Future(),
        submitted_at=time.perf_counter(),
        cancellation=active_token,
    )

    remaining = remove_cancelled_requests(
        [
            cancelled_request,
            active_request,
        ]
    )

    assert remaining == [active_request]

    assert cancelled_request.result.done()

    with pytest.raises(RolloutCancelled):
        cancelled_request.result.result()

    assert not active_request.result.done()


def test_generation_without_cancellation_token():
    """The original M6.4 backend interface remains supported."""
    request = GenerationRequest(
        prefix=(1, 2, 3),
        result=Future(),
        submitted_at=time.perf_counter(),
    )

    assert remove_cancelled_requests(
        [request]
    ) == [request]

    assert not request.result.done()


def test_training_lease_holds_admission_credits():
    """Taking a batch must not immediately free admission credits."""
    with make_runtime(
        max_active_groups=4,
        buffer_capacity=4,
        max_policy_lag=0,
        admission_groups_per_step=2,
    ) as runtime:
        groups = runtime.take_batch(
            2,
            timeout_s=10,
        )

        assert len(groups) == 2

        stats = runtime.stats()

        # Budget = 2 * (0 + 1) = 2.
        assert stats.admitted_groups == 2
        assert stats.training_groups == 2

        assert stats.outstanding_groups == 2

        assert stats.in_flight_groups == 0
        assert stats.ready_groups == 0

        with pytest.raises(
            RuntimeError,
            match="lease",
        ):
            runtime.take_batch(
                2,
                timeout_s=1,
            )

        # Simulate a batch with no learning signal.
        runtime.finish_batch_without_update()

        next_groups = runtime.take_batch(
            2,
            timeout_s=10,
        )

        assert len(next_groups) == 2

        assert runtime.stats().admitted_groups == 4

        runtime.finish_batch_without_update()


def test_publish_weights_releases_training_lease():
    """Weight publication releases credits and advances version."""
    with make_runtime(
        max_active_groups=4,
        buffer_capacity=4,
        max_policy_lag=0,
        admission_groups_per_step=2,
    ) as runtime:
        groups = runtime.take_batch(
            2,
            timeout_s=10,
        )

        assert all(
            group.policy_version == 0
            for group in groups
        )

        assert runtime.stats().training_groups == 2

        runtime.publish_weights(
            WeightSnapshot(
                version=1,
                state_dict={},
            )
        )

        next_groups = runtime.take_batch(
            2,
            timeout_s=10,
        )

        assert all(
            group.policy_version == 1
            for group in next_groups
        )

        assert runtime.stats().stale_dropped == 0

        runtime.finish_batch_without_update()