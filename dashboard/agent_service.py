"""Application service for running and recording one agent investigation."""

from dashboard.agent_architectures import run_investigation_stream


def investigate_and_log(review, config, true_filtered, tracker=None):
    """Stream trace events and record one completed judgment consistently.

    Errors and turn-cap fallbacks remain visible to the UI but are not recorded
    as completed model judgments unless the runner returned a valid verdict.
    """
    if tracker is None:
        from dashboard import mlflow_tracking as tracker

    n_tool_calls = 0
    for event in run_investigation_stream(review, config):
        if event.get("type") == "tool_call":
            n_tool_calls += 1
        if (event.get("type") == "final"
                and event.get("predicted_filtered") is not None
                and not event.get("_incomplete")):
            extra_tags = {
                "framework": config.get("architecture", "agno"),
                "architecture": config.get("architecture", "agno"),
            }
            if "confidence_calibrated" in event:
                extra_tags["confidence_calibrated"] = str(bool(event["confidence_calibrated"])).lower()
            if event.get("rank_percentile") is not None:
                extra_tags["rank_percentile"] = str(event["rank_percentile"])
                extra_tags["in_training"] = str(bool(event.get("in_training"))).lower()
            if event.get("jev_threshold") is not None:
                extra_tags["decision_threshold"] = str(event["jev_threshold"])
            if event.get("jev_method") is not None:
                extra_tags["jev_method"] = str(event["jev_method"])
            if event.get("jev_decision_value") is not None:
                extra_tags["jev_decision_value"] = str(event["jev_decision_value"])
            if event.get("jev_choice_probabilities"):
                extra_tags["jev_choice_probabilities"] = str(event["jev_choice_probabilities"])
            tracker.log_judgment(
                judge_type="agent",
                config_version=config["version"],
                review_id=review["review_id"],
                true_filtered=bool(true_filtered),
                predicted_filtered=event["predicted_filtered"],
                confidence=event.get("confidence"),
                primary_signal=event.get("primary_signal"),
                reasoning=event.get("reasoning"),
                turns_used=event.get("turns_used"),
                n_tool_calls=n_tool_calls,
                provider=config.get("provider"),
                model=config.get("model"),
                temperature=None if config.get("architecture") in ("jev", "trained") else config.get("temperature"),
                extra_tags=extra_tags,
            )
        yield event
