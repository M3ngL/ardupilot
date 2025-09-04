#pragma once
class WindowBuffer {
public:
    float buffer[20] = {0};  // 存储数据的缓冲区
    int capacity = 20;  // 缓冲区的最大容量（窗口大小）
    int head;  // 指向最新数据的位置
    bool filled;  // 是否填满了一个完整窗口

public:
    WindowBuffer(const int size) : head(0), filled(false) {
    }

    // 添加新数据，旧数据被覆盖
    void add(float value) {
        buffer[head] = value;  // 覆盖当前位置的数据
        head = (head + 1) % capacity;  // 循环移动索引
        if (head == 0) filled = true;  // 标记缓冲区已满
    }

    std::array<float, 20> get_window() const {
        std::array<float, 20> window; // 声明为静态局部数组

        if (!filled && head == 0) return window; // 还没填满时返回空

        int start = filled ? head : 0; // 如果填满了，从 `head` 开始，否则从索引 0

        for (int i = 0; i < capacity; ++i) {
            window[i] = buffer[(start + i) % capacity];
        }

        return window;
    }

};
