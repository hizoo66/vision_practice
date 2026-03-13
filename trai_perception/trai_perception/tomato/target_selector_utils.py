"""토마토 타겟 선택 유틸리티

우선순위:
1. stem과 tomato가 둘 다 보이는지 (매칭 여부)
2. 가장 가까운 토마토 (depth 기준)
"""

from typing import Optional

from trai_interface.msg import TomatoTarget


def has_both_tomato_and_stem(target: Optional[TomatoTarget]) -> bool:
    """tomato와 stem이 둘 다 감지됐는지 확인한다."""
    if target is None:
        return False

    tomato_area = int(getattr(target, "tomato_area_px", 0) or 0)
    stem_area = int(getattr(target, "stem_area_px", 0) or 0)

    return tomato_area > 0 and stem_area > 0


def get_depth(target: Optional[TomatoTarget]) -> float:
    """타겟 depth 값을 반환한다.
    값이 없거나 0 이하면 무한대를 반환한다."""
    if target is None:
        return float("inf")

    depth = float(target.pose.pose.position.z)
    if depth > 0:
        return depth
    return float("inf")


def is_better(
    candidate: TomatoTarget,
    current: Optional[TomatoTarget],
) -> bool:
    """후보가 현재 타겟보다 우선인지 판단한다.
    매칭 상태를 먼저 보고 이후 depth를 비교한다."""
    if candidate is None:
        return False
    if current is None:
        return True
    
    cand_matched = has_both_tomato_and_stem(candidate)
    curr_matched = has_both_tomato_and_stem(current)

    if cand_matched and not curr_matched:
        return True
    if curr_matched and not cand_matched:
        return False

    cand_depth = get_depth(candidate)
    curr_depth = get_depth(current)

    return cand_depth < curr_depth


def select_best_target(targets: list[TomatoTarget]) -> Optional[TomatoTarget]:
    """타겟 리스트에서 최적의 타겟 하나를 선택한다."""
    if not targets:
        return None

    best = None
    for target in targets:
        if is_better(target, best):
            best = target

    return best
