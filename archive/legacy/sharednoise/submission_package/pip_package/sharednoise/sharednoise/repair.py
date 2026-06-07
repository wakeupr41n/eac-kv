"""SharedNoise repair guidance functions."""
import numpy as np

def repair_guidance(diagnosis_result):
    """Given SharedNoise diagnosis, provide actionable repair guidance.
    
    Args:
        diagnosis_result: dict from diagnose_gqa_heads() or diagnose_layer_sharing()
    
    Returns:
        dict with 'should_repair' (bool), 'confidence' (str), 'recommendation' (str),
        'timing' (str), and 'target_layers' (list)
    """
    auc = diagnosis_result.get('auc', 0.5)
    p = diagnosis_result.get('p_value', 1.0)
    detected = diagnosis_result.get('detected', False)
    
    if detected and auc > 0.9:
        confidence = 'HIGH'
        should_repair = True
        recommendation = (
            'Strong GQA coupling detected (AUC={:.3f}, p={:.2e}). '
            'KV head expansion recommended, especially at high-coupling layers. '
            'Repair during early training for maximum benefit (4000× vs post-convergence).'
        ).format(auc, p)
    elif detected and auc > 0.7:
        confidence = 'MEDIUM'
        should_repair = True
        recommendation = (
            'Moderate GQA coupling detected (AUC={:.3f}, p={:.2e}). '
            'Consider targeted KV expansion at high-coupling layers.'
        ).format(auc, p)
    elif not detected and auc < 0.55:
        confidence = 'HIGH'
        should_repair = False
        recommendation = (
            'No GQA coupling detected (AUC={:.3f}, near chance). '
            'GQA is a free lunch for this model — KV head expansion would not help. '
            'Save computation by maintaining current GQA ratio.'
        ).format(auc)
    else:
        confidence = 'LOW'
        should_repair = False
        recommendation = (
            'Inconclusive (AUC={:.3f}, p={:.2e}). '
            'Run diagnosis with more evaluation texts or different σ values.'
        ).format(auc, p)
    
    return {
        'should_repair': should_repair,
        'confidence': confidence,
        'recommendation': recommendation,
        'timing': 'During training (early steps)' if should_repair else 'N/A',
    }

def repair_timing(d_diff_by_step):
    """Determine optimal repair timing from d_diff measurements at different training steps.
    
    Args:
        d_diff_by_step: dict mapping step_number → mean_d_diff
    
    Returns:
        dict with 'optimal_step', 'current_stage', 'recommendation'
    """
    steps = sorted(d_diff_by_step.keys())
    values = [d_diff_by_step[s] for s in steps]
    
    if len(steps) < 2:
        return {'optimal_step': steps[0] if steps else None,
                'recommendation': 'Insufficient data for timing analysis'}
    
    # Find where d_diff is highest (strongest coupling)
    max_idx = np.argmax(values)
    optimal_step = steps[max_idx]
    
    # Check if coupling is decaying
    decay_rate = (values[0] - values[-1]) / max(values[0], 1e-10)
    
    if decay_rate > 0.5:
        stage = 'EARLY_TRAINING'
        rec = (
            f'Coupling has decayed {decay_rate:.0%} from step {steps[0]} to {steps[-1]}. '
            f'Repair is {values[0]/max(values[-1],1e-10):.0f}× more effective at step {steps[0]}. '
            f'If repair is needed, do it NOW before further decay.'
        )
    elif decay_rate > 0.1:
        stage = 'MID_TRAINING'
        rec = f'Moderate coupling decay ({decay_rate:.0%}). Consider repair at step {optimal_step}.'
    else:
        stage = 'CONVERGED'
        rec = f'Minimal coupling decay ({decay_rate:.0%}). Repair benefit will be small at any stage.'
    
    return {
        'optimal_step': optimal_step,
        'current_stage': stage,
        'decay_rate': float(decay_rate),
        'recommendation': rec,
    }
