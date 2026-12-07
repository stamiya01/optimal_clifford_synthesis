def bipartite_edge_coloring(edges, num_left, num_right):
    left_degree = [0] * num_left
    right_degree = [0] * num_right
    for u, v in edges:
        left_degree[u] += 1
        right_degree[v] += 1
    num_colors = max(left_degree + right_degree, default=0)

    used_left = [dict() for _ in range(num_left)]
    used_right = [dict() for _ in range(num_right)]
    free_left = [set(range(num_colors)) if left_degree[u] else set() for u in range(num_left)]
    free_right = [set(range(num_colors)) if right_degree[v] else set() for v in range(num_right)]
    colors = [None] * len(edges)

    def set_color(edge, color):
        u, v = edges[edge]
        colors[edge] = color
        used_left[u][color] = edge
        used_right[v][color] = edge
        free_left[u].discard(color)
        free_right[v].discard(color)

    def clear_color(edge):
        u, v = edges[edge]
        color = colors[edge]
        del used_left[u][color]
        del used_right[v][color]
        free_left[u].add(color)
        free_right[v].add(color)

    for edge, (u, v) in enumerate(edges):
        a = min(free_left[u])
        if a not in free_right[v]:
            b = min(free_right[v])
            path = []
            vertex, on_right, color = v, True, a
            while True:
                used = used_right[vertex] if on_right else used_left[vertex]
                if color not in used:
                    break
                path_edge = used[color]
                path.append(path_edge)
                vertex = edges[path_edge][0] if on_right else edges[path_edge][1]
                on_right = not on_right
                color = b if color == a else a
            new_colors = [b if colors[e] == a else a for e in path]
            for e in path:
                clear_color(e)
            for e, color in zip(path, new_colors):
                set_color(e, color)
        set_color(edge, a)
    layers = [[] for _ in range(num_colors)]
    for edge, color in zip(edges, colors):
        layers[color].append(edge)
    return layers
