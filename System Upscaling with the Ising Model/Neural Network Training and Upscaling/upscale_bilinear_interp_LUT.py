for s0 in [-1,1]:
    for s1 in [-1,1]:
        for s2 in [-1,1]:
            for s3 in [-1,1]:
                s0 = (s0 + 1)>>1
                s1 = (s1 + 1)>>1
                s2 = (s2 + 1)>>1
                s3 = (s3 + 1)>>1
                key = s0 | (s1 << 1) | (s2 << 2) | (s3 << 3)
                value = [s0, 0.5 * (s0 + s2), 0.5 * (s0 + s1), 0.25 * (s0 + s1 + s2 + s3)]
                print(key,value)