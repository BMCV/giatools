import giatools
if __name__ == '__main__':

    tool = giatools.ToolBaseplate(params_required=False)
    tool.add_input_image('mask', broadcast_axes='C')
    tool.add_input_image('image')
    tool.add_output_image('output')
    tool.parser.add_argument('--joint_axes', required=True)
    for section in tool.run(
        tool.parse_args().raw_args.joint_axes
    ):
        section['output'] = section['image'].data * (
            section['mask'].data != 0
        )
    output = tool.processor.outputs['output']
    print(output.normalize_axes_like(output.original_axes))
