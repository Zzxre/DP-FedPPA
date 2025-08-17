def adjust_learning_rate(round_num, total_rounds, initial_lr):
    if round_num >= int(total_rounds * 0.75):
        return initial_lr * 0.25  # 衰减两次：1/2 再 1/2
    elif round_num >= int(total_rounds * 0.50):
        return initial_lr * 0.5   # 衰减一次
    else:
        return initial_lr  