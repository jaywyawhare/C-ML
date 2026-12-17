#include "core/protobuf_mini.h"
#include <string.h>

/**
 * Bind a reader to a byte buffer, starting the cursor at offset 0.
 * @param reader (PBReader*)
 * @param data (const uint8_t*)
 * @param length (size_t)
 * @return (void)
 */
void pb_reader_init(PBReader* reader, const uint8_t* data, size_t length) {
    if (!reader)
        return;
    reader->data   = data;
    reader->length = length;
    reader->pos    = 0;
    reader->error  = false;
}

/**
 * Mark the reader malformed and move the cursor to the end so every loop over it stops.
 * @param reader (PBReader*)
 * @return (void)
 */
static void pb_fail(PBReader* reader) {
    reader->error = true;
    reader->pos   = reader->length;
}

/**
 * True when at least @p n unread bytes remain; otherwise fails the reader.
 * @param reader (PBReader*)
 * @param n (size_t)
 * @return (bool)
 */
static bool pb_need(PBReader* reader, size_t n) {
    if (reader->error || reader->pos > reader->length || reader->length - reader->pos < n) {
        pb_fail(reader);
        return false;
    }
    return true;
}

/**
 * Decode a base-128 varint, advancing the cursor; a truncated or over-long (more than 10
 * bytes) varint fails the reader and returns 0.
 * @param reader (PBReader*)
 * @return (uint64_t)
 */
uint64_t pb_read_varint(PBReader* reader) {
    uint64_t result = 0;

    for (int shift = 0; shift < 70; shift += 7) {
        if (!pb_need(reader, 1))
            return 0;
        uint8_t byte = reader->data[reader->pos++];
        result |= (uint64_t)(byte & 0x7F) << shift;
        if ((byte & 0x80) == 0)
            return result;
    }
    pb_fail(reader);
    return 0;
}

/**
 * Read a signed varint, undoing protobuf's zigzag encoding.
 * @param reader (PBReader*)
 * @return (int64_t)
 */
int64_t pb_read_svarint(PBReader* reader) {
    uint64_t n = pb_read_varint(reader);
    return (int64_t)((n >> 1) ^ (-(n & 1)));
}

/**
 * Read a little-endian fixed 32-bit field; fails the reader and returns 0 if fewer than 4
 * bytes remain.
 * @param reader (PBReader*)
 * @return (uint32_t)
 */
uint32_t pb_read_fixed32(PBReader* reader) {
    if (!pb_need(reader, 4))
        return 0;

    uint32_t v = 0;
    v |= (uint32_t)reader->data[reader->pos + 0];
    v |= (uint32_t)reader->data[reader->pos + 1] << 8;
    v |= (uint32_t)reader->data[reader->pos + 2] << 16;
    v |= (uint32_t)reader->data[reader->pos + 3] << 24;
    reader->pos += 4;
    return v;
}

/**
 * Read a little-endian fixed 64-bit field; fails the reader and returns 0 if fewer than 8
 * bytes remain.
 * @param reader (PBReader*)
 * @return (uint64_t)
 */
uint64_t pb_read_fixed64(PBReader* reader) {
    if (!pb_need(reader, 8))
        return 0;

    uint64_t v = 0;
    for (int i = 0; i < 8; i++) {
        v |= (uint64_t)reader->data[reader->pos + (size_t)i] << (i * 8);
    }
    reader->pos += 8;
    return v;
}

/**
 * Reinterpret a fixed32 field's bits as an IEEE-754 float.
 * @param reader (PBReader*)
 * @return (float)
 */
float pb_read_float(PBReader* reader) {
    uint32_t bits = pb_read_fixed32(reader);
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

/**
 * Reinterpret a fixed64 field's bits as an IEEE-754 double.
 * @param reader (PBReader*)
 * @return (double)
 */
double pb_read_double(PBReader* reader) {
    uint64_t bits = pb_read_fixed64(reader);
    double d;
    memcpy(&d, &bits, sizeof(d));
    return d;
}

/**
 * Read one tag plus its value into @p field. Returns false at end of buffer, on a
 * zero field number, an unknown wire type, or a length that overruns the buffer.
 * @param reader (PBReader*)
 * @param field (PBField*)
 * @return (bool)
 */
bool pb_read_field(PBReader* reader, PBField* field) {
    if (!reader || !field)
        return false;
    if (reader->error || reader->pos >= reader->length)
        return false;

    uint64_t tag        = pb_read_varint(reader);
    field->field_number = (uint32_t)(tag >> 3);
    field->wire_type    = (PBWireType)(tag & 7);

    if (reader->error || field->field_number == 0 || tag >> 32) {
        pb_fail(reader);
        return false;
    }

    switch (field->wire_type) {
    case PB_WIRE_VARINT:
        field->value.varint = pb_read_varint(reader);
        break;

    case PB_WIRE_FIXED64:
        field->value.fixed64 = pb_read_fixed64(reader);
        break;

    case PB_WIRE_LEN: {
        uint64_t len = pb_read_varint(reader);
        if (reader->error)
            return false;
        if (len > (uint64_t)(reader->length - reader->pos)) {
            pb_fail(reader);
            return false;
        }
        field->value.bytes.data   = reader->data + reader->pos;
        field->value.bytes.length = (size_t)len;
        reader->pos += (size_t)len;
        break;
    }

    case PB_WIRE_FIXED32:
        field->value.fixed32 = pb_read_fixed32(reader);
        break;

    default:
        pb_fail(reader);
        return false;
    }

    return !reader->error;
}

/**
 * Make a sub-reader over a LEN field's payload (for nested messages); empty otherwise.
 * @param field (const PBField*)
 * @return (PBReader)
 */
PBReader pb_reader_sub(const PBField* field) {
    PBReader sub;
    if (field && field->wire_type == PB_WIRE_LEN) {
        sub.data   = field->value.bytes.data;
        sub.length = field->value.bytes.length;
    } else {
        sub.data   = NULL;
        sub.length = 0;
    }
    sub.pos   = 0;
    sub.error = false;
    return sub;
}

/**
 * View a LEN field as a (non-terminated) string; sets @p out_len, NULL for non-LEN.
 * @param field (const PBField*)
 * @param out_len (size_t*)
 * @return (const char*)
 */
const char* pb_field_string(const PBField* field, size_t* out_len) {
    if (!field || field->wire_type != PB_WIRE_LEN) {
        if (out_len)
            *out_len = 0;
        return NULL;
    }
    if (out_len)
        *out_len = field->value.bytes.length;
    return (const char*)field->value.bytes.data;
}

/**
 * True while the cursor has not reached the end of the buffer.
 * @param reader (const PBReader*)
 * @return (bool)
 */
bool pb_reader_has_data(const PBReader* reader) {
    if (!reader)
        return false;
    return !reader->error && reader->pos < reader->length;
}
