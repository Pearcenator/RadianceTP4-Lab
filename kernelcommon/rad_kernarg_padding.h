// Clear implicit padding before a typed kernel argument is copied to AQL/PassTape.
#ifndef RAD_KERNARG_PADDING_H
#define RAD_KERNARG_PADDING_H

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>

namespace rad_kernarg {

// unique_object_representations rejects IEEE floats because +0 and -0 compare equal.
template<class T>
inline constexpr bool byte_complete_scalar =
    (std::is_same_v<T, float> && sizeof(float) == 4 && std::numeric_limits<float>::is_iec559) ||
    (std::is_same_v<T, double> && sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);

template<class T>
inline constexpr bool byte_complete = std::has_unique_object_representations_v<T> ||
                                      byte_complete_scalar<T>;

template<class T, class = void>
inline constexpr size_t vector_bytes = 0;

#if defined(__has_builtin)
#if __has_builtin(__builtin_vectorelements)
template<class T>
inline constexpr size_t vector_bytes<T, std::void_t<decltype(__builtin_vectorelements(std::declval<T>()))>> = [] {
    using E = std::remove_reference_t<decltype(std::declval<T>()[0])>;
    if constexpr (byte_complete<E> && !std::is_same_v<E, bool>)
        return __builtin_vectorelements(std::declval<T>()) * sizeof(E);
    else
        return size_t{0};
}();
#endif
#endif

// Clang with binding packs can decompose the actual C++ type even in C++17. Never
// duplicate a list of ABI offsets in the launcher or read bytes between fields.
#if defined(__clang__) && __cpp_structured_bindings >= 202411L
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc++26-extensions"

template<class T>
constexpr bool byte_complete_layout() {
    if constexpr (byte_complete<T> || vector_bytes<T> == sizeof(T)) return true;
    else if constexpr (std::is_array_v<T>) return byte_complete_layout<std::remove_extent_t<T>>();
    else return false;
}

template<class T>
void copy_fields(unsigned char* dst, const T& value) {
    if constexpr (byte_complete_layout<T>()) {
        std::memcpy(dst, std::addressof(value), sizeof(T));
    } else if constexpr (vector_bytes<T> != 0) {
        static_assert(vector_bytes<T> < sizeof(T));
        std::memcpy(dst, std::addressof(value), vector_bytes<T>);
    } else if constexpr (std::is_array_v<T>) {
        for (size_t i = 0; i < std::extent_v<T>; ++i)
            copy_fields(dst + i * sizeof(value[i]), value[i]);
    } else if constexpr (std::is_aggregate_v<T> && std::is_standard_layout_v<T> && !std::is_union_v<T>) {
        const auto& [...fields] = value;
        const auto base = reinterpret_cast<uintptr_t>(std::addressof(value));
        (copy_fields(dst + (reinterpret_cast<uintptr_t>(std::addressof(fields)) - base), fields), ...);
    } else {
        static_assert(byte_complete<T>, "unsupported padded kernel argument type");
    }
}
#pragma clang diagnostic pop
#endif

template<class T>
void clear_padding(T& value) {
    static_assert(std::is_trivially_copyable_v<T> && !std::is_union_v<T>,
                  "kernel arguments need ordinary trivially copyable representations");
#if defined(__clang__) && __cpp_structured_bindings >= 202411L
    if constexpr (!byte_complete_layout<T>()) {
        unsigned char bytes[sizeof(T)]{};
        copy_fields(bytes, value);
        std::memcpy(std::addressof(value), bytes, sizeof(T));
    }
#else
    static_assert(byte_complete<T>, "padded kernel arguments require a compiler with padding cleanup");
    (void)value;
#endif
}

}  // namespace rad_kernarg
#endif  // RAD_KERNARG_PADDING_H
