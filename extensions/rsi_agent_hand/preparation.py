"""Worker hooks without archived pose suggestions or load calibration."""
from .bridge import prepare

__all__=["prepare","recommended_query","calibrated_ring","lift_recipe","pending_lift","shortlist","support_recipe"]

def recommended_query(session,entry,visual):
    # Do not turn an example or a historical successful contact into the new decision.
    return None


def calibrated_ring(candidate):
    return False


def lift_recipe(candidate,session=None):
    return None


def pending_lift(session,candidate,*,start=None):
    return None,"unmeasured_vertical_only"


def compensated_palm(*args):
    raise ValueError("an_independent_calibration_is_required")


def support_recipe(visual,query):
    return {}


def shortlist(session,candidates,visual,limit=5,**kwargs):
    return [dict(candidate_id=c["id"],rank_score=c["preview"]["rank_score"],
                 source=c["provider"]) for c in candidates[:limit]]
