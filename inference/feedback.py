def generate_feedback(score):
    if score > 85:
        return "Excellent form. Maintain consistency."
    elif score > 60:
        return "Good motion, refine timing and posture."
    else:
        return "Focus on alignment and smoother transitions."
